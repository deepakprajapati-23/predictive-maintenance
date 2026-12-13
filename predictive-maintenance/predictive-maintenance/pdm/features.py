"""Streaming feature engineering.

`FeatureEngine` is the single implementation used by BOTH training (replaying simulated
history) and serving (live stream), which rules out training/serving skew.

It keeps a ring buffer of the last 12 h (144 ticks) per machine and tolerates missing
values: short gaps are forward-filled, window statistics ignore NaNs, and a
`missing_frac` feature lets the model see how trustworthy the window is.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .config import SENSOR_META, SENSORS

SHORT_WINDOW = 12        # 1 h
LONG_WINDOW = 144        # 12 h
MIN_SAMPLES = 12         # ticks needed before a machine can be scored
MAX_FFILL = 6            # forward-fill gaps up to 30 min for the "last" value
MIN_VALID = 4            # valid points needed inside a window for its statistics

STATS = ("last", "mean_s", "std_s", "mean_l", "std_l", "slope_l")
FEATURE_NAMES: tuple[str, ...] = tuple(f"{s}__{stat}" for s in SENSORS for stat in STATS) + ("missing_frac",)

_LO = np.array([SENSOR_META[s]["lo"] for s in SENSORS])
_HI = np.array([SENSOR_META[s]["hi"] for s in SENSORS])


def sanitize(values: Mapping[str, object]) -> np.ndarray:
    """Dict of raw readings -> float vector; anything non-numeric or implausible becomes NaN."""
    out = np.full(len(SENSORS), np.nan)
    for i, name in enumerate(SENSORS):
        raw = values.get(name)
        if isinstance(raw, bool) or raw is None:
            continue
        try:
            x = float(raw)
        except (TypeError, ValueError):
            continue
        if np.isfinite(x) and _LO[i] <= x <= _HI[i]:
            out[i] = x
    return out


def _masked_stats(window: np.ndarray, min_valid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NaN-aware mean, std and least-squares slope per column (no numpy warnings)."""
    mask = ~np.isnan(window)
    count = mask.sum(axis=0)
    data = np.where(mask, window, 0.0)
    safe = np.maximum(count, 1)
    mean = data.sum(axis=0) / safe
    dev = np.where(mask, window - mean, 0.0)
    std = np.sqrt((dev ** 2).sum(axis=0) / safe)
    x = np.arange(window.shape[0], dtype=float)[:, None] * mask
    x_dev = np.where(mask, x - x.sum(axis=0) / safe, 0.0)
    denom = (x_dev ** 2).sum(axis=0)
    slope = np.where(denom > 0, (x_dev * dev).sum(axis=0) / np.where(denom > 0, denom, 1.0), 0.0)
    bad = count < min_valid
    return (np.where(bad, np.nan, mean), np.where(bad, np.nan, std), np.where(bad, np.nan, slope))


class FeatureEngine:
    """Rolling per-machine feature state."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._buf = np.full((LONG_WINDOW, len(SENSORS)), np.nan)
        self.n = 0

    def push(self, x: np.ndarray) -> None:
        self._buf[:-1] = self._buf[1:]
        self._buf[-1] = x
        self.n += 1

    @property
    def ready(self) -> bool:
        return self.n >= MIN_SAMPLES

    def features(self) -> np.ndarray | None:
        """Feature vector in `FEATURE_NAMES` order, or None while the machine is warming up."""
        if not self.ready:
            return None
        w = self._buf[-min(self.n, LONG_WINDOW):]
        short = w[-SHORT_WINDOW:]

        tail = self._buf[-MAX_FFILL:]
        valid = ~np.isnan(tail)
        last_idx = MAX_FFILL - 1 - np.argmax(valid[::-1], axis=0)
        last = np.where(valid.any(axis=0), tail[last_idx, np.arange(len(SENSORS))], np.nan)

        mean_s, std_s, _ = _masked_stats(short, MIN_VALID)
        mean_l, std_l, slope_l = _masked_stats(w, MIN_VALID)
        per_sensor = np.stack([last, mean_s, std_s, mean_l, std_l, slope_l], axis=1).ravel()
        return np.append(per_sensor, np.isnan(w).mean())


def feature_index(sensor: str, stat: str) -> int:
    return FEATURE_NAMES.index(f"{sensor}__{stat}")


def replay(rows: Sequence[Mapping[str, object]]) -> np.ndarray | None:
    """Features after pushing a sequence of raw readings through a fresh engine."""
    engine = FeatureEngine()
    for row in rows:
        engine.push(sanitize(row))
    return engine.features()
