"""Sensor stream producer: steps the simulated fleet and publishes one message per reading.

Run standalone (Kafka deployments):  python -m pdm.producer
It also listens on the control topic so the dashboard's "inject fault" button works.
"""
from __future__ import annotations

import logging
import signal
import threading
import time

from .bus import Bus, make_bus
from .config import TOPIC_CONTROL, TOPIC_READINGS, Settings
from .simulator import Fleet

log = logging.getLogger("pdm.producer")


def run_producer(bus: Bus, fleet: Fleet, stop: threading.Event, tick_seconds: float) -> None:
    next_tick = time.monotonic()
    while not stop.is_set():
        for cmd in bus.poll(TOPIC_CONTROL, 50, 0):
            if cmd.get("cmd") == "inject_fault":
                ok = fleet.inject_fault(str(cmd.get("machine_id")))
                log.info("inject_fault %s -> %s", cmd.get("machine_id"), "ok" if ok else "unknown machine")
        for reading in fleet.step(time.time()):
            bus.publish(TOPIC_READINGS, reading["machine_id"], reading)
        next_tick += tick_seconds
        delay = next_tick - time.monotonic()
        if delay > 0:
            stop.wait(delay)
        else:                                     # fell behind: don't try to "catch up" in a burst
            next_tick = time.monotonic()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    bus = make_bus(settings)
    fleet = Fleet(settings.n_machines, settings.seed)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    log.info("producing %d machines every %.2fs to %s (%s)",
             settings.n_machines, settings.tick_seconds, TOPIC_READINGS, settings.bus_backend)
    try:
        run_producer(bus, fleet, stop, settings.tick_seconds)
    finally:
        bus.close()


if __name__ == "__main__":
    main()
