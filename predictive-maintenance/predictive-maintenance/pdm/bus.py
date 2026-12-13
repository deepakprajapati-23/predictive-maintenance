"""Message bus abstraction: Apache Kafka (production) or an in-process queue (zero-setup).

Both back-ends expose the same two calls so the producer, processor and API never
know which one they run on:

    bus.publish(topic, key, value_dict)
    bus.poll(topic, max_messages, timeout) -> list[dict]
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
from typing import Protocol

from .config import TOPIC_CONTROL, TOPIC_READINGS, Settings

log = logging.getLogger("pdm.bus")


class Bus(Protocol):
    def publish(self, topic: str, key: str, value: dict) -> None: ...
    def poll(self, topic: str, max_messages: int = 500, timeout: float = 0.2) -> list[dict]: ...
    def close(self) -> None: ...


class MemoryBus:
    """Bounded in-process queues. When full, the OLDEST message is dropped (live data > stale data)."""

    def __init__(self, maxsize: int = 20_000):
        self._maxsize = maxsize
        self._queues: dict[str, queue.Queue] = {}
        self._lock = threading.Lock()
        self.dropped = 0

    def _queue(self, topic: str) -> queue.Queue:
        with self._lock:
            return self._queues.setdefault(topic, queue.Queue(self._maxsize))

    def publish(self, topic: str, key: str, value: dict) -> None:
        q = self._queue(topic)
        while True:
            try:
                q.put_nowait(value)
                return
            except queue.Full:
                try:
                    q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass

    def poll(self, topic: str, max_messages: int = 500, timeout: float = 0.2) -> list[dict]:
        q, out = self._queue(topic), []
        try:
            out.append(q.get(timeout=timeout))
        except queue.Empty:
            return out
        while len(out) < max_messages:
            try:
                out.append(q.get_nowait())
            except queue.Empty:
                break
        return out

    def close(self) -> None:
        pass


class KafkaBus:
    """Thin wrapper over confluent-kafka. Consumers start at the latest offset for a new group."""

    def __init__(self, bootstrap: str, group: str):
        from confluent_kafka import Producer  # imported lazily: not needed for the memory bus

        self._bootstrap, self._group = bootstrap, group
        self._producer = Producer({"bootstrap.servers": bootstrap, "linger.ms": 20, "acks": "1"})
        self._consumers: dict = {}

    def ensure_topics(self, topics: list[str], partitions: int = 3, wait_seconds: float = 60.0) -> None:
        """Wait for the broker, then create topics if missing (idempotent)."""
        from confluent_kafka.admin import AdminClient, NewTopic

        admin = AdminClient({"bootstrap.servers": self._bootstrap})
        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                existing = set(admin.list_topics(timeout=5).topics)
                break
            except Exception as exc:  # noqa: BLE001
                if time.monotonic() > deadline:
                    raise RuntimeError(f"Kafka broker {self._bootstrap} not reachable") from exc
                log.info("waiting for Kafka broker at %s ...", self._bootstrap)
                time.sleep(2)
        missing = [NewTopic(t, num_partitions=partitions, replication_factor=1) for t in topics if t not in existing]
        for topic, future in admin.create_topics(missing).items():
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001 - "already exists" races are fine
                log.info("topic %s: %s", topic, exc)

    def publish(self, topic: str, key: str, value: dict) -> None:
        payload = json.dumps(value, separators=(",", ":")).encode()
        try:
            self._producer.produce(topic, key=key.encode(), value=payload)
        except BufferError:                       # local queue full: let the client drain, then retry once
            self._producer.poll(0.5)
            self._producer.produce(topic, key=key.encode(), value=payload)
        self._producer.poll(0)

    def _consumer(self, topic: str):
        if topic not in self._consumers:
            from confluent_kafka import Consumer

            consumer = Consumer({
                "bootstrap.servers": self._bootstrap,
                "group.id": f"{self._group}.{topic}",
                "auto.offset.reset": "latest",
                "enable.auto.commit": True,
            })
            consumer.subscribe([topic])
            self._consumers[topic] = consumer
        return self._consumers[topic]

    def poll(self, topic: str, max_messages: int = 500, timeout: float = 0.2) -> list[dict]:
        out = []
        for msg in self._consumer(topic).consume(num_messages=max_messages, timeout=timeout):
            if msg.error():
                log.warning("kafka error: %s", msg.error())
                continue
            try:
                out.append(json.loads(msg.value()))
            except (ValueError, TypeError):
                log.warning("dropping undecodable message on %s", topic)
        return out

    def close(self) -> None:
        self._producer.flush(5)
        for consumer in self._consumers.values():
            consumer.close()


def make_bus(settings: Settings) -> Bus:
    if settings.bus_backend == "kafka":
        bus = KafkaBus(settings.kafka_bootstrap, settings.kafka_group)
        bus.ensure_topics([TOPIC_READINGS, TOPIC_CONTROL])
        return bus
    return MemoryBus()
