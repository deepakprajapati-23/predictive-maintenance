"""Central configuration: the sensor catalogue and environment-driven settings."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

# --- Sensor catalogue --------------------------------------------------------------
SENSORS: tuple[str, ...] = (
    "temperature_c",
    "vibration_mm_s",
    "pressure_bar",
    "rpm",
    "motor_current_a",
    "oil_particles_ppm",
)

# `lo`/`hi` are physical plausibility bounds: readings outside them are treated as
# sensor faults and become "missing" instead of poisoning the features.
SENSOR_META: dict[str, dict] = {
    "temperature_c": {"label": "Bearing temperature", "unit": "°C", "lo": -20.0, "hi": 200.0},
    "vibration_mm_s": {"label": "Vibration (RMS)", "unit": "mm/s", "lo": 0.0, "hi": 50.0},
    "pressure_bar": {"label": "Line pressure", "unit": "bar", "lo": 0.0, "hi": 20.0},
    "rpm": {"label": "Shaft speed", "unit": "rpm", "lo": 0.0, "hi": 4000.0},
    "motor_current_a": {"label": "Motor current", "unit": "A", "lo": 0.0, "hi": 200.0},
    "oil_particles_ppm": {"label": "Oil particles", "unit": "ppm", "lo": 0.0, "hi": 500.0},
}

# --- Time base ---------------------------------------------------------------------
TICK_MINUTES = 5                                  # one reading = 5 minutes of machine time
HORIZON_TICKS = 24 * 60 // TICK_MINUTES           # "failure within 24 h" = 288 ticks

# --- Topics ------------------------------------------------------------------------
TOPIC_READINGS = "pdm.sensor-readings"
TOPIC_CONTROL = "pdm.control"


def _bool(value: str | None, default: bool | None) -> bool | None:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # transport
    bus_backend: str = "memory"              # "memory" (single process) or "kafka"
    kafka_bootstrap: str = "localhost:9092"
    kafka_group: str = "pdm-processor"
    # model
    model_path: str = "models/model.joblib"
    # simulator
    n_machines: int = 8
    tick_seconds: float = 0.25
    seed: int = 7
    run_simulator: bool = True               # in-process simulator (memory backend only)
    history_len: int = 600
    # alert policy
    alert_threshold: float = 0.7
    alert_clear_threshold: float = 0.5
    alert_consecutive: int = 3
    alert_renotify_seconds: float = 1800.0
    # channels
    webhook_url: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_starttls: bool = True
    email_from: str = "pdm-alerts@example.com"
    email_to: tuple[str, ...] = field(default_factory=tuple)
    twilio_sid: str = ""
    twilio_token: str = ""
    twilio_from: str = ""
    sms_to: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_env(cls) -> "Settings":
        backend = _env("BUS_BACKEND", "memory").lower()
        run_sim = _bool(os.environ.get("RUN_SIMULATOR"), None)
        return cls(
            bus_backend=backend,
            kafka_bootstrap=_env("KAFKA_BOOTSTRAP", "localhost:9092"),
            kafka_group=_env("KAFKA_GROUP", "pdm-processor"),
            model_path=_env("MODEL_PATH", "models/model.joblib"),
            n_machines=int(_env("N_MACHINES", "8")),
            tick_seconds=float(_env("TICK_SECONDS", "0.25")),
            seed=int(_env("SEED", "7")),
            run_simulator=(backend == "memory") if run_sim is None else run_sim,
            history_len=int(_env("HISTORY_LEN", "600")),
            alert_threshold=float(_env("ALERT_THRESHOLD", "0.7")),
            alert_clear_threshold=float(_env("ALERT_CLEAR_THRESHOLD", "0.5")),
            alert_consecutive=int(_env("ALERT_CONSECUTIVE", "3")),
            alert_renotify_seconds=float(_env("ALERT_RENOTIFY_SECONDS", "1800")),
            webhook_url=_env("ALERT_WEBHOOK_URL"),
            smtp_host=_env("SMTP_HOST"),
            smtp_port=int(_env("SMTP_PORT", "587")),
            smtp_user=_env("SMTP_USER"),
            smtp_password=_env("SMTP_PASSWORD"),
            smtp_starttls=bool(_bool(os.environ.get("SMTP_STARTTLS"), True)),
            email_from=_env("ALERT_EMAIL_FROM", "pdm-alerts@example.com"),
            email_to=tuple(x.strip() for x in _env("ALERT_EMAIL_TO").split(",") if x.strip()),
            twilio_sid=_env("TWILIO_ACCOUNT_SID"),
            twilio_token=_env("TWILIO_AUTH_TOKEN"),
            twilio_from=_env("TWILIO_FROM"),
            sms_to=tuple(x.strip() for x in _env("ALERT_SMS_TO").split(",") if x.strip()),
        )
