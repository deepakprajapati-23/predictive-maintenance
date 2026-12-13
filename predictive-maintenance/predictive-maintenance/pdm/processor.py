"""Stream processor: readings in -> features -> failure probability -> alerts.

Robustness features
* malformed messages are rejected and counted, never crash the loop
* implausible/missing values become NaN (handled by the feature engine and the model)
* batches are scored in ONE `predict_proba` call, and only the newest reading per
  machine in a batch is scored, so the processor sheds load instead of falling
  behind when the stream is faster than the model
* a fleet-level drift monitor flags sensors whose live level moves away from the
  training distribution (e.g. a fleet-wide recalibration or season change)
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .alerts import AlertEngine
from .config import SENSORS
from .features import FEATURE_NAMES, FeatureEngine, feature_index, replay, sanitize

log = logging.getLogger("pdm.processor")

WARNING_PROB = 0.5
DRIFT_Z = 1.5
_MEAN_S_IDX = np.array([feature_index(s, "mean_s") for s in SENSORS])
_MISSING_IDX = FEATURE_NAMES.index("missing_frac")


@dataclass
class MachineState:
    engine: FeatureEngine = field(default_factory=FeatureEngine)
    history: deque = field(default_factory=deque)
    latest: dict | None = None
    mean_s: np.ndarray | None = None


def _clean(x: float) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


class Processor:
    def __init__(self, bundle: dict, alerts: AlertEngine, history_len: int = 600):
        self.model = bundle["model"]
        self.bundle = bundle
        self.alerts = alerts
        self.history_len = history_len
        self.ref_mean = np.array([bundle["reference"]["mean_s"][s] for s in SENSORS])
        self.ref_std = np.maximum(np.array([bundle["reference"]["std_s"][s] for s in SENSORS]), 1e-9)
        self._machines: dict[str, MachineState] = {}
        self._events: deque[dict] = deque(maxlen=50)
        self._lock = threading.Lock()
        self._rate: deque[tuple[float, int]] = deque(maxlen=12)
        self.stats = {"processed": 0, "scored": 0, "rejected": 0, "model_errors": 0,
                      "latency_ms": None, "score_ms": None}

    # -- ingestion ------------------------------------------------------------------
    def process_batch(self, readings: list[dict]) -> list[dict]:
        results: list[dict] = []
        with self._lock:
            newest: dict[str, tuple[dict, np.ndarray]] = {}
            for reading in readings:
                parsed = self._ingest(reading)
                if parsed is None:
                    continue
                machine_id, x, is_failure = parsed
                if is_failure:
                    newest.pop(machine_id, None)
                else:
                    newest[machine_id] = (reading, x)
            rows, meta = [], []
            for machine_id, (reading, _) in newest.items():
                state = self._machines[machine_id]
                feats = state.engine.features()
                if feats is None:
                    self._record(machine_id, reading, None, feats, [])
                else:
                    rows.append(feats)
                    meta.append((machine_id, reading))
            if rows:
                probs = self._score(np.vstack(rows))
                for (machine_id, reading), feats, prob in zip(meta, rows, probs):
                    results.append(self._record(machine_id, reading, prob, feats, self._drivers(feats)))
            self._update_stats(readings)
        return results

    def _ingest(self, reading: dict) -> tuple[str, np.ndarray, bool] | None:
        try:
            machine_id = str(reading["machine_id"])
            values = reading["values"]
            float(reading["ts"])
            if not isinstance(values, dict):
                raise TypeError("values must be an object")
        except (KeyError, TypeError, ValueError, AttributeError):
            self.stats["rejected"] += 1
            return None
        state = self._machines.setdefault(machine_id, MachineState(history=deque(maxlen=self.history_len)))
        if reading.get("event") == "failure":
            event = self.alerts.on_failure(machine_id, float(reading["ts"]), reading.get("tick"))
            self._events.appendleft(event)
            state.engine.reset()
            state.mean_s = None
            return machine_id, np.full(len(SENSORS), np.nan), True
        x = sanitize(values)
        state.engine.push(x)
        return machine_id, x, False

    def _score(self, X: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        try:
            probs = self.model.predict_proba(X)[:, 1]
        except Exception:  # noqa: BLE001 - keep streaming if the model call fails
            log.exception("model scoring failed for a batch of %d", len(X))
            self.stats["model_errors"] += 1
            probs = np.full(len(X), np.nan)
        ms = (time.perf_counter() - t0) * 1000
        prev = self.stats["score_ms"]
        self.stats["score_ms"] = round(ms if prev is None else 0.8 * prev + 0.2 * ms, 2)
        self.stats["scored"] += len(X)
        return probs

    def _drivers(self, feats: np.ndarray) -> list[dict]:
        z = (feats[_MEAN_S_IDX] - self.ref_mean) / self.ref_std
        order = np.argsort(-np.nan_to_num(np.abs(z)))[:3]
        return [{"sensor": SENSORS[i], "z": round(float(z[i]), 2)} for i in order if np.isfinite(z[i])]

    def _record(self, machine_id: str, reading: dict, prob: float | None, feats, drivers: list[dict]) -> dict:
        state = self._machines[machine_id]
        ts = float(reading["ts"])
        values = {s: _clean(reading["values"].get(s)) if isinstance(reading["values"].get(s), (int, float))
                  else None for s in SENSORS}
        prob = None if prob is None or not np.isfinite(prob) else float(prob)
        alert_event = None
        if prob is not None:
            alert_event = self.alerts.update(machine_id, prob, ts, drivers, reading.get("tick"))
            state.mean_s = feats[_MEAN_S_IDX]
        is_open = self.alerts.is_open(machine_id)
        status = ("warming" if feats is None else "critical" if is_open
                  else "warning" if (prob or 0) >= WARNING_PROB else "ok")
        record = {
            "machine_id": machine_id, "ts": ts, "tick": reading.get("tick"), "values": values,
            "prob": None if prob is None else round(prob, 4), "status": status, "drivers": drivers,
            "missing_frac": None if feats is None else round(float(feats[_MISSING_IDX]), 3),
        }
        state.latest = record
        state.history.append({"ts": ts, "p": record["prob"], "v": [values[s] for s in SENSORS]})
        return {**record, "alert": alert_event}

    def _update_stats(self, readings: list[dict]) -> None:
        now = time.time()
        self.stats["processed"] += len(readings)
        self._rate.append((now, self.stats["processed"]))
        lags = [now - float(r["ts"]) for r in readings if isinstance(r.get("ts"), (int, float))]
        if lags:
            lag_ms = float(np.mean(lags)) * 1000
            prev = self.stats["latency_ms"]
            self.stats["latency_ms"] = round(lag_ms if prev is None else 0.8 * prev + 0.2 * lag_ms, 1)

    # -- ad-hoc scoring (model-serving endpoint) --------------------------------------
    def score_window(self, rows: list[dict]) -> dict:
        feats = replay([r if isinstance(r, dict) else {} for r in rows])
        if feats is None:
            return {"ready": False, "probability": None, "detail": "need at least 12 readings"}
        prob = float(self._score(feats[None, :])[0])
        return {"ready": True, "probability": None if not np.isfinite(prob) else round(prob, 4),
                "drivers": self._drivers(feats), "alert": prob >= self.alerts.policy.threshold,
                "missing_frac": round(float(feats[_MISSING_IDX]), 3)}

    # -- read side ------------------------------------------------------------------
    def history(self, machine_id: str, n: int = 300) -> dict | None:
        with self._lock:
            state = self._machines.get(machine_id)
            if state is None:
                return None
            return {"machine_id": machine_id, "sensors": list(SENSORS), "points": list(state.history)[-n:]}

    def drift(self) -> dict:
        """Fleet median of 1 h sensor means vs training reference; robust to a few degrading machines."""
        means = [s.mean_s for s in self._machines.values() if s.mean_s is not None]
        if len(means) < 3:
            return {"ready": False, "sensors": []}
        z = (np.nanmedian(np.vstack(means), axis=0) - self.ref_mean) / self.ref_std
        sensors = [{"sensor": s, "z": round(float(v), 2), "drifting": bool(abs(v) > DRIFT_Z)}
                   for s, v in zip(SENSORS, z)]
        return {"ready": True, "threshold": DRIFT_Z, "sensors": sensors,
                "any_drift": any(x["drifting"] for x in sensors)}

    def snapshot(self) -> dict:
        with self._lock:
            machines = [s.latest for _, s in sorted(self._machines.items()) if s.latest]
            rate = 0.0
            if len(self._rate) >= 2 and self._rate[-1][0] > self._rate[0][0]:
                rate = (self._rate[-1][1] - self._rate[0][1]) / (self._rate[-1][0] - self._rate[0][0])
            stats = {**self.stats, "msgs_per_sec": round(rate, 1)}
            drift = self.drift()
            events = list(self._events)
        return {"now": time.time(), "machines": machines, "alerts": self.alerts.recent(30),
                "failures": events[:10], "stats": stats, "drift": drift,
                "threshold": self.alerts.policy.threshold}
