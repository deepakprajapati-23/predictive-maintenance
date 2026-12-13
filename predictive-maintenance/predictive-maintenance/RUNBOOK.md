# Runbook: deploying and operating the predictive maintenance stack

## 1. Components

| Service | Image / command | Role | Port |
|---|---|---|---|
| `redpanda` | `redpandadata/redpanda` | Kafka-API broker; topics `pdm.sensor-readings`, `pdm.control` | internal 9092 |
| `trainer` | `python -m pdm.train` | One-shot: trains the model into the `models` volume if absent | n/a |
| `producer` | `python -m pdm.producer` | Simulated sensor fleet publishes to Kafka; listens for "inject fault" | n/a |
| `api` | `uvicorn pdm.api:app` | Consumes the stream, builds features, scores, alerts, serves dashboard + REST | 8000 |
| `mailpit` | `axllent/mailpit` | Local SMTP sink so alert e-mails can be inspected | 8025 (UI) |

Start order is enforced by compose: `redpanda` healthy → `trainer` done → `producer` and `api`.

## 2. Prerequisites

* Docker Engine 24+ with the Compose plugin (v2), about 2 GB free RAM and 1 GB disk.
* Outbound access to Docker Hub and PyPI at build time. Runtime needs none, except for Twilio if SMS is enabled.
* Ports 8000 and 8025 free on the host.

## 3. Deploy

```bash
git clone <repo> && cd predictive-maintenance
cp .env.example .env            # optional: set e-mail, webhook, SMS, threshold
docker compose up --build -d
docker compose ps               # redpanda: healthy, trainer: exited (0), others: running
docker compose logs -f trainer  # first run only: shows training metrics, takes ~2 min
```

Open `http://localhost:8000`. Machines appear after about 10 seconds, since 12 readings are needed before scoring.

### Verify

| Check | Command | Expected |
|---|---|---|
| API healthy | `curl localhost:8000/health` | `"status":"ok"`, `"bus":"kafka"` |
| Data flowing | `curl -s localhost:8000/api/state \| jq .stats` | `processed` increasing, `msgs_per_sec` ≈ 32 |
| Model loaded | `curl -s localhost:8000/api/model \| jq .metrics.test` | ROC-AUC ≈ 0.97 |
| Alert path | `curl -X POST localhost:8000/api/alerts/test` | alert JSON, `deliveries` filled within seconds |
| E-mail | open `http://localhost:8025` | a `[PDM] TEST` message |
| End to end | dashboard → select a machine → **Inject fault** | within 1-3 minutes the card turns critical, an alert is logged and delivered; later a `FAILURE` entry shows the lead time |
| Scoring API | see §7 | probability between 0 and 1 |

### Stop, restart, reset

```bash
docker compose stop                 # keep state
docker compose down                 # remove containers, keep the trained model volume
docker compose down -v              # also delete the model, so the next start retrains
```

## 4. Configuration (environment variables)

Set in `.env` or the shell. Compose passes them through.

| Variable | Default | Meaning |
|---|---|---|
| `ALERT_THRESHOLD` | `0.7` | Probability at or above which an alert may open |
| `ALERT_CLEAR_THRESHOLD` | `0.5` | Probability below which an open alert may clear |
| `ALERT_CONSECUTIVE` | `3` | Consecutive readings needed to open or clear |
| `ALERT_RENOTIFY_SECONDS` | `1800` | Re-send a still-open alert after this long |
| `ALERT_WEBHOOK_URL` | sink inside the API | Slack/Teams/PagerDuty-style endpoint (receives JSON with a `text` field) |
| `ALERT_EMAIL_TO` | `oncall@example.com` | Comma-separated recipients |
| `SMTP_HOST` / `SMTP_PORT` / `SMTP_USER` / `SMTP_PASSWORD` / `SMTP_STARTTLS` | mailpit | Mail server. For a real server set host, port 587, credentials, `SMTP_STARTTLS=true` |
| `ALERT_EMAIL_FROM` | `pdm-alerts@example.com` | Sender address |
| `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN` / `TWILIO_FROM` / `ALERT_SMS_TO` | empty | Enables SMS (new critical alerts only). All four are required |
| `N_MACHINES` / `TICK_SECONDS` | `8` / `0.25` | Simulated fleet size and speed (one tick = 5 machine-minutes) |
| `TRAIN_MACHINES` / `TRAIN_TICKS` | `30` / `11520` | Size of the training simulation |
| `BUS_BACKEND` | `kafka` in compose, `memory` locally | Transport |
| `KAFKA_BOOTSTRAP` | `redpanda:9092` | Broker address |
| `MODEL_PATH` | `/models/model.joblib` | Model bundle |
| `HISTORY_LEN` | `600` | Points kept per machine for the dashboard charts |

Channels activate automatically when their settings are present; the `api` log lists them at `/health`.
An alert is delivered to every enabled channel: webhook gets all events, e-mail gets open/re-notify/failure,
SMS gets only newly opened alerts. Failed deliveries are retried 3 times (1 s, 2 s backoff) and then shown with a red ✗ in the dashboard and logged.

## 5. Run without Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pdm.train --machines 30 --ticks 11520 --out models
ALERT_WEBHOOK_URL=http://127.0.0.1:8000/api/webhook-sink uvicorn pdm.api:app --port 8000
```

`BUS_BACKEND=memory` (the local default) runs the simulator inside the API process. To use an existing Kafka,
set `BUS_BACKEND=kafka KAFKA_BOOTSTRAP=host:9092` and run `python -m pdm.producer` as a separate process.

## 6. Operating procedures

**Change the alert threshold.** Set `ALERT_THRESHOLD` (and keep `ALERT_CLEAR_THRESHOLD` ≤ it), then
`docker compose up -d api`. Raising it means fewer false alarms and later warnings; lowering it means earlier warnings and more false alarms.
Check the trade-off first: `models/metrics.json` reports false alerts per machine-month at the training threshold.

**Retrain.** `docker compose run --rm trainer python -m pdm.train --out /models` then `docker compose restart api`.
Compare `/api/model` metrics before and after. Keep a copy of the previous `model.joblib` for rollback
(`docker compose cp api:/models/model.joblib ./model.backup.joblib`).

**Use real data.** Replace the simulator with your historian/IoT feed. Publish JSON to `pdm.sensor-readings` in this shape:

```json
{"machine_id":"PUMP-17","ts":1797143720.5,"tick":1042,
 "values":{"temperature_c":71.2,"vibration_mm_s":2.1,"pressure_bar":6.0,
           "rpm":1490,"motor_current_a":40.3,"oil_particles_ppm":15.4},
 "event":null}
```

Missing sensors may be `null` or absent. A repair/failure is reported with `"event":"failure"`. Then rebuild
`train.py`'s data loading to read labelled history in the same window format (the `FeatureEngine` stays the same).
`tick` is optional but needed to report lead times; readings should be at a regular interval (5 minutes here; change
`TICK_MINUTES` in `config.py` if yours differs).

**Scale out.** The topic has 3 partitions keyed by machine id. Run more `api` replicas with the same `KAFKA_GROUP`
and Kafka splits machines between them. Note the dashboard of each replica then shows only its share of the fleet, so
for a large fleet put alerts/state behind a shared store (see §9).

**Drift.** In *Sensor drift*, a sensor flagged ⚠ means the fleet-wide level moved more than 1.5σ from training. Check
for recalibration, a firmware change or seasonal change; if it is real and permanent, retrain on recent data.

## 7. Scoring API (model serving)

```bash
curl -s -X POST localhost:8000/api/predict -H 'content-type: application/json' -d '{
  "readings": [ {"temperature_c":70,"vibration_mm_s":2.0,"pressure_bar":6.0,"rpm":1500,
                 "motor_current_a":40,"oil_particles_ppm":15}, ... at least 12 chronological readings ... ]
}'
# {"ready":true,"probability":0.02,"drivers":[...],"alert":false,"missing_frac":0.0}
```

Interactive docs: `http://localhost:8000/docs`.

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `api` exits: "model file ... not found" | Trainer failed or volume was wiped | `docker compose logs trainer`; `docker compose up trainer` |
| `api`/`producer` logs "waiting for Kafka broker" for a long time | Broker unhealthy | `docker compose logs redpanda`; give it more memory (`--memory`), check ports |
| Dashboard empty, `processed` stuck at 0 | Producer not running, or topics mismatch | `docker compose logs producer`; check `KAFKA_BOOTSTRAP` is the same for both |
| Dashboard shows "reconnecting…" | API restarting, or a proxy buffers SSE | Wait; behind nginx set `proxy_buffering off` for `/api/stream` |
| Alerts shown with red ✗ | Webhook/SMTP/Twilio unreachable or rejected | Hover the badge for the error; check URL, credentials, egress firewall |
| No alerts although machines look bad | Probability below the threshold or fewer than 3 consecutive ticks | See `/api/state`; lower `ALERT_THRESHOLD`/`ALERT_CONSECUTIVE` if appropriate |
| `rejected` counter rising | Messages missing `machine_id`, `ts` or `values` | Fix the publisher's schema |
| `latency_ms` growing | Processor slower than the stream | Add partitions plus `api` replicas; the processor already sheds load by scoring only the newest reading per machine |
| Many "no data" values | Sensor dropouts or outages | Expected at low rates (the model tolerates it); investigate if `missing in window` stays high |

## 9. Before going to production

This stack is a demonstrator. Before real use, address:

* **Security**: add authentication (SSO or reverse proxy) to the API and dashboard, enable TLS, Kafka auth (SASL/TLS), keep secrets in a secret manager instead of `.env`. The `/api/webhook-sink` demo endpoint should be removed.
* **State**: alert history and per-machine state live in API memory and vanish on restart. Persist them (Postgres/Redis) and use a Kafka consumer-group commit strategy that matches your delivery guarantee (this build commits automatically, so it is at-most-once on crash).
* **Real labels and monitoring**: retrain on real failure history, track precision/recall of fired alerts against actual work orders, and schedule periodic retraining.
* **Kafka**: use a multi-broker cluster with replication factor ≥ 3 instead of the single-node Redpanda.
