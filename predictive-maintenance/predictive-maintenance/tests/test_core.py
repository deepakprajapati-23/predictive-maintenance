"""Unit tests for feature engineering, the simulator and the alert policy."""
import numpy as np
import pytest

from pdm.alerts import AlertEngine, AlertPolicy
from pdm.config import SENSORS
from pdm.features import FEATURE_NAMES, MIN_SAMPLES, FeatureEngine, feature_index, sanitize
from pdm.simulator import Fleet, Machine


def reading(**overrides):
    base = {"temperature_c": 70.0, "vibration_mm_s": 2.0, "pressure_bar": 6.0,
            "rpm": 1500.0, "motor_current_a": 40.0, "oil_particles_ppm": 15.0}
    return {**base, **overrides}


# --- features ----------------------------------------------------------------------
def test_sanitize_turns_bad_values_into_nan():
    x = sanitize(reading(temperature_c="hot", vibration_mm_s=999, pressure_bar=None, rpm=float("inf")))
    assert np.isnan(x[:4]).all() and not np.isnan(x[4:]).any()


def test_engine_warms_up_then_emits_full_vector():
    engine = FeatureEngine()
    for _ in range(MIN_SAMPLES - 1):
        engine.push(sanitize(reading()))
    assert engine.features() is None
    engine.push(sanitize(reading()))
    feats = engine.features()
    assert feats.shape == (len(FEATURE_NAMES),) and not np.isnan(feats).any()


def test_engine_survives_total_sensor_outage():
    engine = FeatureEngine()
    for _ in range(40):
        engine.push(sanitize(reading()))
    for _ in range(20):
        engine.push(sanitize({}))                       # everything missing
    feats = engine.features()
    assert np.isnan(feats[feature_index("temperature_c", "last")])        # gap longer than forward-fill
    assert 0.0 < feats[FEATURE_NAMES.index("missing_frac")] < 1.0
    assert not np.isnan(feats[feature_index("temperature_c", "mean_l")])  # long window still informative


def test_short_gap_is_forward_filled_and_slope_detects_trend():
    engine = FeatureEngine()
    for i in range(60):
        engine.push(sanitize(reading(temperature_c=60 + 0.5 * i)))
    engine.push(sanitize(reading(temperature_c=None)))
    feats = engine.features()
    assert feats[feature_index("temperature_c", "last")] == pytest.approx(60 + 0.5 * 59)
    assert feats[feature_index("temperature_c", "slope_l")] == pytest.approx(0.5, rel=0.05)


# --- simulator ---------------------------------------------------------------------
def test_simulator_is_deterministic_and_emits_missing_data():
    a = [r for _ in range(300) for r in Fleet(2, seed=1, staggered=False).step(0.0)]
    b = [r for _ in range(300) for r in Fleet(2, seed=1, staggered=False).step(0.0)]
    assert a == b
    fleet, nones = Fleet(3, seed=3), 0
    for t in range(2000):
        nones += sum(v is None for r in fleet.step(float(t)) for v in r["values"].values())
    assert nones > 0


def test_machine_degrades_and_fails():
    machine = Machine("T", np.random.default_rng(0))
    events = [machine.step(0.0)["event"] for _ in range(machine.life)]
    assert events[-1] == "failure" and events.count("failure") == 1


def test_inject_fault_raises_progress():
    fleet = Fleet(2, seed=5, staggered=False)
    assert fleet.inject_fault("M-01") and not fleet.inject_fault("nope")
    assert fleet.machines["M-01"].progress >= 0.44


# --- alert policy ------------------------------------------------------------------
def test_policy_needs_consecutive_ticks_and_has_hysteresis():
    p = AlertPolicy(threshold=0.7, clear=0.5, consecutive=3)
    assert [p.update("m", x) for x in (0.9, 0.9, 0.2, 0.9, 0.9)] == [None] * 5     # streak broken
    assert p.update("m", 0.95) == "open"
    assert [p.update("m", x) for x in (0.6, 0.6, 0.6)] == [None] * 3               # between thresholds: stays open
    assert [p.update("m", x) for x in (0.1, 0.1, 0.1)] == [None, None, "clear"]
    assert not p.is_open("m")


def test_policy_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        AlertPolicy(threshold=0.4, clear=0.6)


class Recorder:
    name, types = "recorder", frozenset({"open", "failure", "renotify", "test", "clear"})

    def __init__(self, fail_times=0):
        self.sent, self.fail_times = [], fail_times

    def send(self, alert):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise ConnectionError("boom")
        self.sent.append(alert["type"])
        return "ok"


def wait_for(cond, timeout=3.0):
    import time
    end = time.time() + timeout
    while time.time() < end and not cond():
        time.sleep(0.01)
    return cond()


def test_engine_notifies_retries_and_reports_lead_time():
    rec = Recorder(fail_times=2)                                    # first two attempts fail, third succeeds
    engine = AlertEngine(AlertPolicy(0.7, 0.5, 2), [rec], retries=3, backoff_seconds=0.01)
    assert engine.update("m", 0.9, 100.0, [], tick=10) is None
    alert = engine.update("m", 0.9, 101.0, [{"sensor": "rpm", "z": -3.0}], tick=11)
    assert alert["type"] == "open" and engine.is_open("m")
    assert wait_for(lambda: rec.sent == ["open"])
    assert alert["deliveries"][0]["ok"]
    failure = engine.on_failure("m", 160.0, tick=11 + 24)          # 24 ticks x 5 min = 2 h
    assert failure["warned"] and failure["lead_time_hours"] == pytest.approx(2.0)
    assert not engine.is_open("m")
    engine.close()


def test_failed_delivery_is_reported_not_raised():
    rec = Recorder(fail_times=99)
    engine = AlertEngine(AlertPolicy(0.7, 0.5, 1), [rec], retries=2, backoff_seconds=0.01)
    alert = engine.update("m", 0.99, 1.0, [])
    assert wait_for(lambda: alert["deliveries"])
    assert alert["deliveries"][0]["ok"] is False
    engine.close()


def test_renotify_after_interval():
    rec = Recorder()
    engine = AlertEngine(AlertPolicy(0.7, 0.5, 1), [rec], renotify_seconds=60)
    assert engine.update("m", 0.9, 0.0, [])["type"] == "open"
    assert engine.update("m", 0.9, 30.0, []) is None
    assert engine.update("m", 0.9, 61.0, [])["type"] == "renotify"
    engine.close()
