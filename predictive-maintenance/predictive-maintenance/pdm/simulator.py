"""Sensor data generator for a fleet of rotating machines.

Each machine runs through repeated life cycles: healthy operation, a gradual
degradation ramp (3-6 days) and then a failure followed by a repair/reset.
The generator deliberately includes the messy realities the pipeline must handle:

* random sensor dropouts and short whole-machine outages (missing data)
* slow calibration drift on one sensor that is NOT a failure precursor
* transient spikes and benign "hot spell" excursions (false-alarm bait)
* three different failure modes that each affect a different subset of sensors
"""
from __future__ import annotations

import numpy as np

from .config import SENSORS, TICK_MINUTES

TICKS_PER_DAY = 24 * 60 // TICK_MINUTES

_ORDER = {s: i for i, s in enumerate(SENSORS)}


def _vec(**kwargs: float) -> np.ndarray:
    out = np.zeros(len(SENSORS))
    for name, value in kwargs.items():
        out[_ORDER[name]] = value
    return out


NOMINAL = _vec(temperature_c=70.0, vibration_mm_s=2.0, pressure_bar=6.0,
               rpm=1500.0, motor_current_a=40.0, oil_particles_ppm=15.0)
NOISE = _vec(temperature_c=1.2, vibration_mm_s=0.25, pressure_bar=0.08,
             rpm=12.0, motor_current_a=0.8, oil_particles_ppm=2.0)
LOAD_EFFECT = _vec(temperature_c=3.0, vibration_mm_s=0.15, rpm=-8.0, motor_current_a=2.0)
EXCURSION = _vec(temperature_c=1.0, motor_current_a=0.3)      # per unit of excursion magnitude
EXPONENT = np.array([1.2, 1.5, 1.2, 1.2, 1.2, 2.0])           # degradation curve shape per sensor

# Sensor shift at 100 % degradation for each failure mode.
FAILURE_MODES: dict[str, np.ndarray] = {
    "bearing": _vec(temperature_c=16, vibration_mm_s=4.0, motor_current_a=5, rpm=-40),
    "seal_leak": _vec(pressure_bar=-1.0, oil_particles_ppm=45, temperature_c=8),
    "electrical": _vec(motor_current_a=9, rpm=-100, temperature_c=12),
}

DROPOUT_PROB = 0.02          # per sensor per tick
OUTAGE_PROB = 0.001          # per machine per tick; lasts 3-20 ticks
SPIKE_PROB = 0.002           # per sensor per tick


class Machine:
    """One machine with its own random life cycle."""

    def __init__(self, machine_id: str, rng: np.random.Generator, initial_age_fraction: float = 0.0):
        self.id = machine_id
        self.rng = rng
        self.tick = 0
        self.phase = rng.uniform(0, 2 * np.pi)
        self._new_life()
        self.age = int(initial_age_fraction * self.life)

    def _new_life(self) -> None:
        r = self.rng
        self.age = 0
        self.life = int(r.integers(2200, 4200))                     # ~8-14.5 days
        self.ramp = int(r.integers(3 * TICKS_PER_DAY, 6 * TICKS_PER_DAY))
        self.mode = str(r.choice(list(FAILURE_MODES)))
        self.severity = r.uniform(0.6, 1.2)
        self.offset = NOMINAL * r.normal(0, 0.03, len(SENSORS))      # unit-to-unit variation
        self.drift = np.zeros(len(SENSORS))                          # per-tick calibration drift
        if r.random() < 0.3:
            j = int(r.integers(len(SENSORS)))
            self.drift[j] = r.choice([-1, 1]) * NOISE[j] * r.uniform(2, 5) / self.life
        self.excursion = None
        if r.random() < 0.5:
            start = int(r.integers(0, self.life - 700))
            self.excursion = (start, start + int(r.integers(150, 600)), r.uniform(4, 8))
        self.outage_left = 0

    @property
    def progress(self) -> float:
        """Degradation progress in [0, 1]; 0 while healthy, 1 at failure."""
        return float(np.clip((self.age - (self.life - self.ramp)) / self.ramp, 0.0, 1.0))

    def jump_to_progress(self, progress: float) -> None:
        """Fast-forward into the degradation ramp (used by the demo 'inject fault' button)."""
        self.age = max(self.age, int(self.life - self.ramp + progress * self.ramp))

    def step(self, ts: float) -> dict:
        r = self.rng
        self.age += 1
        self.tick += 1
        p = self.progress
        load = 0.5 + 0.5 * np.sin(2 * np.pi * self.tick / TICKS_PER_DAY + self.phase)

        v = NOMINAL + self.offset + NOISE * r.standard_normal(len(SENSORS))
        v += LOAD_EFFECT * load
        v += self.severity * FAILURE_MODES[self.mode] * p ** EXPONENT
        v += self.drift * self.age
        if self.excursion and self.excursion[0] <= self.age < self.excursion[1]:
            v += EXCURSION * self.excursion[2]
        spikes = r.random(len(SENSORS)) < SPIKE_PROB
        v += spikes * r.choice([-1.0, 1.0], len(SENSORS)) * NOISE * 6

        missing = r.random(len(SENSORS)) < DROPOUT_PROB
        if self.outage_left == 0 and r.random() < OUTAGE_PROB:
            self.outage_left = int(r.integers(3, 21))
        if self.outage_left > 0:
            self.outage_left -= 1
            missing[:] = True
        v[missing] = np.nan

        event = None
        if self.age >= self.life:
            event = "failure"
            self._new_life()                                         # repaired and restarted
        return {
            "machine_id": self.id,
            "ts": ts,
            "tick": self.tick,
            "values": {s: (None if np.isnan(x) else round(float(x), 3)) for s, x in zip(SENSORS, v)},
            "event": event,
        }


class Fleet:
    """A set of machines stepped together, one reading per machine per tick."""

    def __init__(self, n_machines: int = 8, seed: int = 7, staggered: bool = True):
        rng = np.random.default_rng(seed)
        self.machines = {
            f"M-{i + 1:02d}": Machine(
                f"M-{i + 1:02d}",
                np.random.default_rng(rng.integers(2**32)),
                initial_age_fraction=rng.uniform(0.0, 0.9) if staggered else 0.0,
            )
            for i in range(n_machines)
        }

    def step(self, ts: float) -> list[dict]:
        return [m.step(ts) for m in self.machines.values()]

    def inject_fault(self, machine_id: str, progress: float = 0.45) -> bool:
        machine = self.machines.get(machine_id)
        if machine is None:
            return False
        machine.jump_to_progress(progress)
        return True
