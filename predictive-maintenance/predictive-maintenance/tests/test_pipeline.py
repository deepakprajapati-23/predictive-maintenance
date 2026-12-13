"""Integration tests: processor, drift monitor and the HTTP API on a tiny trained model."""
import time

import pytest
from fastapi.testclient import TestClient

from pdm.api import create_app
from pdm.bus import MemoryBus
from pdm.config import SENSORS, Settings
from pdm.runtime import Runtime
from pdm.simulator import Machine
from pdm.train import train

import numpy as np


@pytest.fixture(scope="session")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    return train(machines=8, ticks=5000, seed=3, out_dir=out, workers=2, threshold=0.7, clear=0.5, consecutive=3)


def make_runtime(bundle, **overrides):
    settings = Settings(run_simulator=False, alert_consecutive=2, **overrides)
    return Runtime(settings, bundle=bundle, bus=MemoryBus())


def test_model_bundle_contents(bundle):
    assert bundle["metrics"]["test"]["roc_auc"] > 0.8
    assert len(bundle["feature_names"]) == bundle["model"].n_features_in_ if hasattr(bundle["model"], "n_features_in_") else True


def test_processor_rejects_garbage_and_keeps_going(bundle):
    rt = make_runtime(bundle)
    results = rt.processor.process_batch([{}, {"machine_id": "A"}, {"machine_id": "A", "ts": "x", "values": {}},
                                          {"machine_id": "A", "ts": time.time(), "values": "nope"}])
    assert results == [] and rt.processor.stats["rejected"] == 4


def test_failing_machine_triggers_alert_before_failure(bundle):
    rt = make_runtime(bundle)
    machine = Machine("M-01", np.random.default_rng(20))   # seed with a clearly detectable failure mode
    machine.jump_to_progress(0.3)
    alert_ticks, failed_at, tick = [], None, 0
    while failed_at is None:
        tick += 1
        r = machine.step(time.time())
        if r["event"] == "failure":
            failed_at = tick
        for out in rt.processor.process_batch([r]):
            if out["alert"] and out["alert"]["type"] == "open":
                alert_ticks.append(tick)
    assert alert_ticks, "no alert fired for a machine that went on to fail"
    assert alert_ticks[0] < failed_at
    assert any(a["type"] == "failure" and a["warned"] for a in rt.alerts.recent(50))
    rt.alerts.close()


def test_drift_monitor_flags_fleet_wide_shift(bundle):
    rt = make_runtime(bundle)
    machines = [Machine(f"M-{i}", np.random.default_rng(i)) for i in range(5)]
    for _ in range(60):
        batch = []
        for m in machines:
            r = m.step(time.time())
            r["values"]["temperature_c"] = None if r["values"]["temperature_c"] is None else r["values"]["temperature_c"] + 30
            batch.append(r)
        rt.processor.process_batch(batch)
    drift = rt.processor.drift()
    assert drift["ready"]
    assert {d["sensor"]: d["drifting"] for d in drift["sensors"]}["temperature_c"]
    rt.alerts.close()


def test_api_endpoints(bundle):
    rt = make_runtime(bundle, n_machines=3)
    with TestClient(create_app(runtime=rt)) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/").status_code == 200
        healthy = [{s: v for s, v in zip(SENSORS, (70, 2.0, 6.0, 1500, 40, 15))} for _ in range(30)]
        body = client.post("/api/predict", json={"readings": healthy}).json()
        assert body["ready"] and 0.0 <= body["probability"] <= 1.0 and body["probability"] < 0.7
        degraded = [{**r, "temperature_c": 95, "vibration_mm_s": 7.5, "oil_particles_ppm": 90} for r in healthy]
        assert client.post("/api/predict", json={"readings": degraded}).json()["probability"] > body["probability"]
        assert client.post("/api/predict", json={"readings": healthy[:3]}).json()["ready"] is False
        assert client.post("/api/predict", json={"readings": []}).status_code == 422
        assert client.get("/api/history/nope").status_code == 404
        assert client.post("/api/machines/nope/inject-fault").status_code == 404
        assert client.post("/api/machines/M-01/inject-fault").status_code == 202
        assert client.post("/api/alerts/test").json()["type"] == "test"
        assert "metrics" in client.get("/api/model").json()
        assert "machines" in client.get("/api/state").json()
