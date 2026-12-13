"""Train, calibrate and evaluate the 24-hour failure classifier.

    python -m pdm.train --machines 30 --ticks 11520 --out models

Training data is produced by replaying simulated machine histories through the same
`FeatureEngine` the live pipeline uses. Machines (not rows) are split into
train / validation / test so no machine's life cycle leaks across splits.
Besides ROC-AUC / PR-AUC the script reports what operators care about: how many real
failures were caught by the live alert policy, with what lead time, and how many
false alerts fire per machine-month.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from .alerts import AlertPolicy
from .config import HORIZON_TICKS, SENSORS, TICK_MINUTES
from .features import FEATURE_NAMES, FeatureEngine, feature_index, sanitize
from .simulator import Machine

MAX_RAMP_TICKS = 6 * 24 * 60 // TICK_MINUTES      # beyond this horizon a machine is surely healthy


def simulate_machine(args: tuple[str, int, int, int]) -> dict:
    """Run one machine for `n_ticks`; returns features, time-to-failure and failure ticks."""
    machine_id, n_ticks, seed, stride = args
    machine = Machine(machine_id, np.random.default_rng(seed))
    engine = FeatureEngine()
    rows, ticks, failures = [], [], []
    for t in range(n_ticks):
        reading = machine.step(ts=t * TICK_MINUTES * 60.0)
        engine.push(sanitize(reading["values"]))
        if reading["event"] == "failure":
            failures.append(t)
            engine.reset()
        elif t % stride == 0 and (f := engine.features()) is not None:
            rows.append(f)
            ticks.append(t)
    ticks, failures = np.array(ticks), np.array(failures)
    nxt = np.searchsorted(failures, ticks, side="right")
    ttf = np.where(nxt < len(failures), failures[np.minimum(nxt, max(len(failures) - 1, 0))] - ticks, np.inf) \
        if len(failures) else np.full(len(ticks), np.inf)
    # Rows in the last 24 h of the run with no later failure have an unknown label.
    labelled = ~((nxt >= len(failures)) & (ticks > n_ticks - HORIZON_TICKS))
    return {"X": np.array(rows), "ttf": ttf, "labelled": labelled, "ticks": ticks,
            "failures": failures, "n_ticks": n_ticks}


def build_split(machine_ids: list[str], n_ticks: int, seed: int, stride: int, workers: int) -> list[dict]:
    jobs = [(m, n_ticks, seed * 1000 + int(m.split("-")[1]), stride) for m in machine_ids]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(simulate_machine, jobs))


def stack(parts: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.vstack([p["X"][p["labelled"]] for p in parts])
    ttf = np.concatenate([p["ttf"][p["labelled"]] for p in parts])
    return X, (ttf <= HORIZON_TICKS).astype(int), ttf


def event_metrics(model, parts: list[dict], policy_kwargs: dict) -> dict:
    """Replay the live alert policy over full-resolution test machines."""
    detected = total = false_alerts = 0
    leads: list[float] = []
    ticks_total = 0
    for part in parts:
        probs = model.predict_proba(part["X"])[:, 1]
        policy, open_tick, opens = AlertPolicy(**policy_kwargs), None, []
        failures, fp = part["failures"], 0

        def close_out(failure_tick: int) -> None:
            nonlocal detected, total, open_tick
            total += 1
            if open_tick is not None:
                detected += 1
                leads.append((failure_tick - open_tick) * TICK_MINUTES / 60)
            policy.reset("m")
            open_tick = None

        for t, p in zip(part["ticks"], probs):
            while fp < len(failures) and failures[fp] < t:
                close_out(int(failures[fp]))
                fp += 1
            if policy.update("m", float(p)) == "open":
                open_tick = int(t)
                opens.append(int(t))
            elif not policy.is_open("m"):
                open_tick = None
        while fp < len(failures):
            close_out(int(failures[fp]))
            fp += 1
        nxt_fail = lambda t: next((f for f in failures if f > t), None)  # noqa: E731
        false_alerts += sum(1 for t in opens if (nf := nxt_fail(t)) is None or nf - t > HORIZON_TICKS)
        ticks_total += part["n_ticks"]
    months = ticks_total * TICK_MINUTES / 60 / 24 / 30
    return {
        "failures_total": total,
        "failures_detected": detected,
        "detection_rate": round(detected / total, 3) if total else None,
        "median_lead_time_hours": round(float(np.median(leads)), 1) if leads else None,
        "false_alerts": false_alerts,
        "false_alerts_per_machine_month": round(false_alerts / months, 2) if months else None,
    }


def train(machines: int, ticks: int, seed: int, out_dir: Path, workers: int, threshold: float,
          clear: float, consecutive: int) -> dict:
    t0 = time.time()
    ids = [f"M-{i + 1:03d}" for i in range(machines)]
    n_test, n_val = max(1, round(machines * 0.15)), max(1, round(machines * 0.15))
    test_ids, val_ids, train_ids = ids[:n_test], ids[n_test:n_test + n_val], ids[n_test + n_val:]
    print(f"simulating {machines} machines x {ticks} ticks "
          f"(train {len(train_ids)} / val {len(val_ids)} / test {len(test_ids)})")
    train_parts = build_split(train_ids, ticks, seed, 3, workers)
    val_parts = build_split(val_ids, ticks, seed, 3, workers)
    test_parts = build_split(test_ids, ticks, seed, 1, workers)      # full resolution for alert replay
    X_tr, y_tr, ttf_tr = stack(train_parts)
    X_va, y_va, _ = stack(val_parts)
    X_te, y_te, _ = stack(test_parts)
    print(f"rows: train {len(y_tr):,} ({y_tr.mean():.1%} positive), val {len(y_va):,}, test {len(y_te):,}")

    candidates = {
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, n_jobs=workers, random_state=seed),
    }
    scores = {}
    for name, est in candidates.items():
        est.fit(X_tr, y_tr)
        scores[name] = float(average_precision_score(y_va, est.predict_proba(X_va)[:, 1]))
        print(f"  {name}: validation PR-AUC {scores[name]:.4f}")
    best = max(scores, key=scores.get)
    # Calibrate so that "0.7" really means ~70 % of such windows precede a failure.
    model = CalibratedClassifierCV(FrozenEstimator(candidates[best]), method="isotonic").fit(X_va, y_va)

    p_te = model.predict_proba(X_te)[:, 1]
    pred = p_te >= threshold
    metrics = {
        "selected_model": best,
        "validation_pr_auc": scores,
        "test": {
            "roc_auc": round(float(roc_auc_score(y_te, p_te)), 4),
            "pr_auc": round(float(average_precision_score(y_te, p_te)), 4),
            "precision_at_threshold": round(float(precision_score(y_te, pred, zero_division=0)), 4),
            "recall_at_threshold": round(float(recall_score(y_te, pred, zero_division=0)), 4),
            "positive_rate": round(float(y_te.mean()), 4),
            "rows": int(len(y_te)),
        },
        "alerting": event_metrics(
            model, test_parts, {"threshold": threshold, "clear": clear, "consecutive": consecutive}),
        "threshold": threshold,
        "horizon_hours": HORIZON_TICKS * TICK_MINUTES / 60,
    }

    rng = np.random.default_rng(seed)
    sub = rng.choice(len(y_te), size=min(3000, len(y_te)), replace=False)
    imp = permutation_importance(model, X_te[sub], y_te[sub], scoring="average_precision",
                                 n_repeats=3, random_state=seed, n_jobs=workers)
    top = np.argsort(imp.importances_mean)[::-1][:10]
    metrics["top_features"] = [{"feature": FEATURE_NAMES[i], "importance": round(float(imp.importances_mean[i]), 4)}
                               for i in top]

    healthy = ~(ttf_tr <= MAX_RAMP_TICKS)                 # includes rows with no later failure (inf)
    reference = {
        "mean_s": {s: float(np.nanmean(X_tr[healthy, feature_index(s, "mean_s")])) for s in SENSORS},
        "std_s": {s: float(np.nanstd(X_tr[healthy, feature_index(s, "mean_s")])) for s in SENSORS},
    }
    bundle = {
        "model": model, "feature_names": list(FEATURE_NAMES), "reference": reference, "metrics": metrics,
        "horizon_ticks": HORIZON_TICKS, "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": time.strftime("%Y%m%d-%H%M%S", time.gmtime()),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / "model.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics["test"], indent=2))
    print(json.dumps(metrics["alerting"], indent=2))
    print(f"saved {out_dir / 'model.joblib'} in {time.time() - t0:.0f}s")
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machines", type=int, default=30)
    ap.add_argument("--ticks", type=int, default=11520, help="ticks per machine (11520 = 40 days)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--clear", type=float, default=0.5)
    ap.add_argument("--consecutive", type=int, default=3)
    a = ap.parse_args()
    train(a.machines, a.ticks, a.seed, a.out, a.workers, a.threshold, a.clear, a.consecutive)


if __name__ == "__main__":
    main()
