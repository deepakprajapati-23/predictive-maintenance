"""Wires bus, processor, alerting and (optionally) the in-process simulator together."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import joblib

from .alerts import AlertEngine, AlertPolicy, build_channels
from .bus import Bus, make_bus
from .config import TOPIC_CONTROL, TOPIC_READINGS, Settings
from .processor import Processor
from .producer import run_producer
from .simulator import Fleet

log = logging.getLogger("pdm.runtime")


def load_bundle(path: str) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"model file {path!r} not found - run `python -m pdm.train` first")
    return joblib.load(path)


def tune_for_serving(model) -> None:
    """Small-batch scoring is ~4x faster without a worker pool (measured: 40 ms -> 9 ms per call)."""
    for calibrated in getattr(model, "calibrated_classifiers_", []):
        inner = getattr(calibrated.estimator, "estimator", calibrated.estimator)
        if hasattr(inner, "n_jobs"):
            inner.n_jobs = 1


class Runtime:
    def __init__(self, settings: Settings, bundle: dict | None = None, bus: Bus | None = None):
        self.settings = settings
        self.bundle = bundle or load_bundle(settings.model_path)
        tune_for_serving(self.bundle["model"])
        self.bus = bus or make_bus(settings)
        policy = AlertPolicy(settings.alert_threshold, settings.alert_clear_threshold, settings.alert_consecutive)
        self.alerts = AlertEngine(policy, build_channels(settings), settings.alert_renotify_seconds)
        self.processor = Processor(self.bundle, self.alerts, settings.history_len)
        self.machine_ids = [f"M-{i + 1:02d}" for i in range(settings.n_machines)]
        self.webhook_sink: list[dict] = []
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        self._spawn(self._consume, "consumer")
        if self.settings.run_simulator:
            fleet = Fleet(self.settings.n_machines, self.settings.seed)
            self._spawn(lambda: run_producer(self.bus, fleet, self._stop, self.settings.tick_seconds), "simulator")
        log.info("runtime started (bus=%s, simulator=%s)", self.settings.bus_backend, self.settings.run_simulator)

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=3)
        self.alerts.close()
        self.bus.close()

    def inject_fault(self, machine_id: str) -> None:
        self.bus.publish(TOPIC_CONTROL, machine_id, {"cmd": "inject_fault", "machine_id": machine_id})

    def _spawn(self, target, name: str) -> None:
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        self._threads.append(thread)

    def _consume(self) -> None:
        while not self._stop.is_set():
            try:
                batch = self.bus.poll(TOPIC_READINGS, 500, 0.2)
                if batch:
                    self.processor.process_batch(batch)
            except Exception:  # noqa: BLE001 - the consumer loop must survive any single bad batch
                log.exception("consumer loop error")
                self._stop.wait(1.0)
