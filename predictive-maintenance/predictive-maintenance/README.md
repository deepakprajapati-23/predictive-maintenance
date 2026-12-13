# Predictive Maintenance Dashboard with Real-Time Alerts

End-to-end predictive maintenance for rotating industrial equipment: a streaming sensor pipeline
(Kafka-compatible), a calibrated 24-hour failure classifier, a live web dashboard, and automated
alerting by webhook, e-mail and SMS, all containerised with Docker.

```
 sensor fleet ──► Kafka topic ──► stream processor ──► failure model ──► alert engine ──► webhook / e-mail / SMS
 (simulator,      pdm.sensor-      · validation          (calibrated       · threshold 0.7
  6 sensors,      readings         · missing-data        random forest     · 3 consecutive ticks
  dropouts,                          handling            or HGB)           · hysteresis + retries
  drift)                           · rolling features        │
                                   · drift monitor           ▼
                                                      FastAPI + SSE ──► live dashboard
                                                      /api/predict       (probabilities, sensors, alerts)
```

## Requirements coverage

| Requirement | Where |
|---|---|
| Streaming ingestion, ≥ 5 sensor metrics | `pdm/simulator.py` (6 sensors) → `pdm/bus.py` (Kafka via Redpanda, or in-process queue) |
| Binary classifier, failure within 24 h | `pdm/train.py` (RF vs. HistGradientBoosting, isotonic calibration), label = failure within 288 ticks × 5 min |
| Real-time dashboard | `pdm/static/index.html` served by `pdm/api.py` (live values, probability, alert feed, drift, model card) |
| Alerting above threshold (0.7) | `pdm/alerts.py`: webhook, SMTP e-mail, Twilio SMS; retries, cooldown, re-notify |
| Docker + runbook | `Dockerfile`, `docker-compose.yml`, [`RUNBOOK.md`](RUNBOOK.md) |
| Missing data, drift, high velocity | see *Robustness* below |

## Quick start

```bash
# A) Everything in Docker (Kafka-compatible broker, producer, model training, API, mail catcher)
docker compose up --build          # first start trains the model (~2 min)
# dashboard: http://localhost:8000      alert e-mails: http://localhost:8025

# B) Local, no Docker, no broker (in-process bus + simulator)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pdm.train                # ~1.5 min, writes models/model.joblib
uvicorn pdm.api:app --port 8000
```

Click **Inject fault** on any machine in the dashboard to push it into degradation and watch the
probability climb, the alert fire (and be delivered), and the failure get logged with the warning
lead time. The simulator compresses time (one tick = 5 machine-minutes), so lead times are reported in
machine-time hours.

## Model results (simulated data, 30 machines × 40 days, machine-level train/val/test split)

| Metric (test machines, never seen in training) | Value |
|---|---|
| ROC-AUC / PR-AUC | 0.977 / 0.808 |
| Precision / recall at 0.7 (per reading) | 0.71 / 0.73 |
| Real failures caught by the live alert policy | 13 of 13 |
| Median warning lead time | 29.4 h |
| False alerts | 1.69 per machine-month |

Selected model: calibrated random forest (validation PR-AUC 0.912 vs. 0.858 for gradient boosting). Full
numbers and top features are in `models/metrics.json` after training.

These figures come from the built-in simulator, not from real plant data, so use them to judge the
pipeline, not as a promise about real equipment. Thirteen test failures is also a small sample. For a real
deployment, retrain on labelled history (see the runbook).

## Design decisions

* **No training/serving skew.** One `FeatureEngine` builds features for both training (replaying simulated
  history) and the live stream. Features are 1 h and 12 h rolling mean/std, 12 h slope, last value and the
  fraction of missing data, for each sensor.
* **Honest evaluation.** Splits are by machine, so a life cycle never leaks across train and test. Beyond AUC
  the training script replays the *same alert policy used live* and reports detection rate, lead time and false alerts.
* **Calibrated probabilities.** Isotonic calibration on a held-out validation set makes "0.7" mean roughly
  "70 % of windows like this precede a failure", which is what makes a fixed alert threshold meaningful.
* **Alerts are rarely noisy.** Opening needs 3 consecutive readings ≥ 0.7; clearing needs 3 below 0.5.
  Notifications go through a thread pool with retries, so a slow mail server never stalls the stream.

## Robustness

* **Missing data**: ~2 % random sensor dropouts and multi-tick outages are simulated. Out-of-range or non-numeric
  values become "missing"; short gaps are forward-filled, window statistics ignore gaps, and trees handle NaN natively.
* **Sensor drift**: the simulator adds slow calibration drift to some machines, so the model learns that a drifting
  sensor alone is not a failure. At runtime a fleet-level monitor compares live sensor levels to the training
  distribution and flags a sensor when the fleet median moves more than 1.5σ (so a few degrading machines don't trigger it).
* **High velocity**: batches are scored in one model call, and when a backlog builds up only the newest reading per
  machine is scored (features are still updated for every reading). Measured on a 2-vCPU sandbox, single
  thread: 3.3k msgs/s with 100 machines and 5.6k msgs/s with 500 (simulator cost included), and 30k msgs/s when
  draining a backlog. Scale further by adding partitions and API replicas; see the runbook.

## Layout

```
pdm/config.py      sensors, settings          pdm/features.py   streaming feature engine
pdm/simulator.py   fleet + failure modes      pdm/processor.py  validation → features → score → alert
pdm/train.py       train/calibrate/evaluate   pdm/alerts.py     policy, channels, engine
pdm/bus.py         Kafka / in-memory bus      pdm/api.py        REST, SSE, dashboard host
pdm/producer.py    stream producer            pdm/static/       dashboard (no external dependencies)
tests/             17 tests                   RUNBOOK.md        deploy and operate
```

Run the tests with `pytest` (about 25 s; one fixture trains a small model).

## Known limitations

* Data is simulated. The Kafka path (`docker compose up`) was written and its config validated, but it could not be
  run in the environment this was built in because no Docker daemon was available. The in-process path was tested end to end.
* The dashboard is a custom web app (as the brief allows), not Power BI or Tableau. `/api/state` and `/api/stream` return JSON
  and could feed either.
* No authentication on the API or dashboard; put it behind your reverse proxy or SSO (see the runbook).
