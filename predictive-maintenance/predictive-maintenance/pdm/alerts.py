"""Alerting: a pure trigger policy, notification channels, and the engine tying them together.

* `AlertPolicy` decides WHEN an alert opens/clears (threshold + consecutive ticks +
  hysteresis). It has no I/O, so training evaluation and live serving share it.
* Channels (webhook, email/SMTP, SMS via Twilio) decide HOW people are told.
* `AlertEngine` keeps an alert log, re-notifies long-running alerts, and sends
  notifications on a thread pool with retries so a slow SMTP server can never stall
  the data stream.
"""
from __future__ import annotations

import base64
import json
import logging
import smtplib
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from email.message import EmailMessage
from typing import Protocol

from .config import TICK_MINUTES, Settings

log = logging.getLogger("pdm.alerts")


# --- Trigger policy ----------------------------------------------------------------
class AlertPolicy:
    """Open after `consecutive` ticks >= threshold; clear after `consecutive` ticks < clear."""

    def __init__(self, threshold: float = 0.7, clear: float = 0.5, consecutive: int = 3):
        if not 0.0 < clear <= threshold <= 1.0:
            raise ValueError("require 0 < clear <= threshold <= 1")
        self.threshold, self.clear, self.consecutive = threshold, clear, max(1, consecutive)
        self._open: dict[str, bool] = {}
        self._streak: dict[str, int] = {}

    def is_open(self, machine_id: str) -> bool:
        return self._open.get(machine_id, False)

    def reset(self, machine_id: str) -> None:
        self._open.pop(machine_id, None)
        self._streak.pop(machine_id, None)

    def update(self, machine_id: str, prob: float) -> str | None:
        """Feed one probability; returns "open", "clear" or None."""
        if self.is_open(machine_id):
            self._streak[machine_id] = self._streak.get(machine_id, 0) + 1 if prob < self.clear else 0
            if self._streak[machine_id] >= self.consecutive:
                self.reset(machine_id)
                return "clear"
            return None
        self._streak[machine_id] = self._streak.get(machine_id, 0) + 1 if prob >= self.threshold else 0
        if self._streak[machine_id] >= self.consecutive:
            self._open[machine_id] = True
            self._streak[machine_id] = 0
            return "open"
        return None


# --- Channels ----------------------------------------------------------------------
class Channel(Protocol):
    name: str
    types: frozenset[str]

    def send(self, alert: dict) -> str: ...


class WebhookChannel:
    """POSTs JSON (also carries a Slack/Teams-compatible `text` field)."""
    name = "webhook"
    types = frozenset({"open", "renotify", "clear", "failure", "test"})

    def __init__(self, url: str):
        self.url = url

    def send(self, alert: dict) -> str:
        payload = {
            "text": alert["message"],
            "event": alert["type"],
            "machine_id": alert["machine_id"],
            "probability": alert["prob"],
            "threshold": alert["threshold"],
            "drivers": alert["drivers"],
            "timestamp": alert["ts"],
        }
        req = urllib.request.Request(
            self.url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return f"HTTP {resp.status}"


class EmailChannel:
    name = "email"
    types = frozenset({"open", "renotify", "failure", "test"})

    def __init__(self, s: Settings):
        self.s = s

    def send(self, alert: dict) -> str:
        msg = EmailMessage()
        msg["Subject"] = f"[PDM] {alert['type'].upper()}: {alert['machine_id']} ({alert['prob']:.0%})"
        msg["From"], msg["To"] = self.s.email_from, ", ".join(self.s.email_to)
        msg.set_content(alert["message"])
        with smtplib.SMTP(self.s.smtp_host, self.s.smtp_port, timeout=10) as smtp:
            if self.s.smtp_starttls:
                smtp.starttls()
            if self.s.smtp_user:
                smtp.login(self.s.smtp_user, self.s.smtp_password)
            smtp.send_message(msg)
        return f"sent to {len(self.s.email_to)} recipient(s)"


class SmsChannel:
    """SMS through the Twilio REST API (stdlib only). Only sent for new critical alerts."""
    name = "sms"
    types = frozenset({"open", "test"})

    def __init__(self, s: Settings):
        self.s = s

    def send(self, alert: dict) -> str:
        url = f"https://api.twilio.com/2010-04-01/Accounts/{self.s.twilio_sid}/Messages.json"
        token = base64.b64encode(f"{self.s.twilio_sid}:{self.s.twilio_token}".encode()).decode()
        for number in self.s.sms_to:
            body = urllib.parse.urlencode(
                {"To": number, "From": self.s.twilio_from, "Body": alert["message"][:300]}
            ).encode()
            req = urllib.request.Request(url, data=body, headers={"Authorization": f"Basic {token}"})
            urllib.request.urlopen(req, timeout=10).close()
        return f"sent to {len(self.s.sms_to)} number(s)"


def build_channels(s: Settings) -> list[Channel]:
    channels: list[Channel] = []
    if s.webhook_url:
        channels.append(WebhookChannel(s.webhook_url))
    if s.smtp_host and s.email_to:
        channels.append(EmailChannel(s))
    if s.twilio_sid and s.twilio_token and s.twilio_from and s.sms_to:
        channels.append(SmsChannel(s))
    return channels


# --- Engine ------------------------------------------------------------------------
class AlertEngine:
    def __init__(self, policy: AlertPolicy, channels: list[Channel], renotify_seconds: float = 1800.0,
                 retries: int = 3, backoff_seconds: float = 1.0, log_size: int = 200):
        self.policy = policy
        self.channels = channels
        self.renotify_seconds = renotify_seconds
        self.retries, self.backoff = retries, backoff_seconds
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="notify")
        self._log: deque[dict] = deque(maxlen=log_size)
        self._opened_tick: dict[str, int] = {}
        self._last_sent: dict[str, float] = {}
        self._seq = 0
        self._lock = threading.Lock()

    # -- public API -----------------------------------------------------------------
    def update(self, machine_id: str, prob: float, ts: float, drivers: list[dict],
               tick: int | None = None) -> dict | None:
        event = self.policy.update(machine_id, prob)
        if event == "open":
            if tick is not None:
                self._opened_tick[machine_id] = tick
            self._last_sent[machine_id] = ts
            return self._emit("open", machine_id, prob, ts, drivers)
        if event == "clear":
            self._opened_tick.pop(machine_id, None)
            return self._emit("clear", machine_id, prob, ts, drivers)
        if self.policy.is_open(machine_id) and ts - self._last_sent.get(machine_id, ts) >= self.renotify_seconds:
            self._last_sent[machine_id] = ts
            return self._emit("renotify", machine_id, prob, ts, drivers)
        return None

    def on_failure(self, machine_id: str, ts: float, tick: int | None = None) -> dict:
        """The machine actually failed; report whether we warned in time (machine-time hours), then reset."""
        opened = self._opened_tick.pop(machine_id, None)
        was_open = self.policy.is_open(machine_id)
        self.policy.reset(machine_id)
        lead = (tick - opened) * TICK_MINUTES / 60 if (was_open and opened is not None and tick is not None) else None
        return self._emit("failure", machine_id, 1.0, ts, [], lead_time_hours=lead, warned=was_open)

    def send_test(self, machine_id: str = "TEST") -> dict:
        return self._emit("test", machine_id, 0.99, time.time(), [{"sensor": "temperature_c", "z": 4.2}])

    def is_open(self, machine_id: str) -> bool:
        return self.policy.is_open(machine_id)

    def recent(self, n: int = 30) -> list[dict]:
        with self._lock:
            return list(self._log)[-n:][::-1]

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # -- internals ------------------------------------------------------------------
    def _message(self, kind: str, machine_id: str, prob: float, drivers: list[dict], **extra) -> str:
        drv = ", ".join(f"{d['sensor']} {d['z']:+.1f}σ" for d in drivers[:3]) or "n/a"
        thr = self.policy.threshold
        if kind in {"open", "renotify", "test"}:
            tag = {"open": "ALERT", "renotify": "STILL ACTIVE", "test": "TEST"}[kind]
            return (f"[{tag}] {machine_id}: failure probability {prob:.0%} (threshold {thr:.0%}) "
                    f"within 24h. Main drivers: {drv}.")
        if kind == "clear":
            return f"[CLEARED] {machine_id}: failure probability back to {prob:.0%}."
        warned = extra.get("warned")
        lead = extra.get("lead_time_hours")
        note = f"warned {lead:.1f} h in advance" if lead is not None else (
            "alert was open" if warned else "NO alert was raised beforehand")
        return f"[FAILURE] {machine_id} failed; {note}."

    def _emit(self, kind: str, machine_id: str, prob: float, ts: float, drivers: list[dict], **extra) -> dict:
        with self._lock:
            self._seq += 1
            alert = {
                "id": self._seq, "type": kind, "machine_id": machine_id, "ts": ts,
                "prob": round(float(prob), 4), "threshold": self.policy.threshold,
                "drivers": drivers, "message": self._message(kind, machine_id, prob, drivers, **extra),
                "deliveries": [], **extra,
            }
            self._log.append(alert)
        log.warning("%s", alert["message"])
        for channel in self.channels:
            if kind in channel.types:
                self._pool.submit(self._deliver, channel, alert)
        return alert

    def _deliver(self, channel: Channel, alert: dict) -> None:
        detail, ok = "", False
        for attempt in range(1, self.retries + 1):
            try:
                detail, ok = channel.send(alert), True
                break
            except Exception as exc:  # noqa: BLE001 - any transport error is retried then reported
                detail = f"{type(exc).__name__}: {exc}"
                if attempt < self.retries:
                    time.sleep(self.backoff * 2 ** (attempt - 1))
        alert["deliveries"].append({"channel": channel.name, "ok": ok, "detail": detail})
        if not ok:
            log.error("delivery via %s failed for alert %s: %s", channel.name, alert["id"], detail)
