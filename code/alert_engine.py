"""Generate deduplicated, persistent-risk alerts from offline twin states."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from digital_twin_core import MODEL_DIR, OUTPUT_DIR

PERSISTENCE_WINDOWS = 3


def main():
    states_path = OUTPUT_DIR / "digital_twin_states.csv"
    if not states_path.exists():
        raise FileNotFoundError(f"{states_path} not found. Run src/inference_engine.py first.")
    states = pd.read_csv(states_path)
    if states.empty:
        pd.DataFrame().to_csv(OUTPUT_DIR / "maintenance_alerts.csv", index=False)
        print("No digital-twin states; no alerts created.")
        return
    registry = json.loads((MODEL_DIR / "best_model.json").read_text(encoding="utf-8"))
    threshold = float(registry.get("risk_threshold", 0.5))
    required = {"event_probability", "predicted_event", "maintenance_recommendation"}
    if not required.issubset(states.columns):
        raise ValueError(f"digital_twin_states.csv must contain {sorted(required)}")
    if "source_file" not in states:
        states["source_file"] = states.get("asset_id", "unknown")
    sort_cols = [c for c in ("source_file", "window_index") if c in states]
    states = states.sort_values(sort_cols).reset_index(drop=True)
    alerts = []
    for source_file, group in states.groupby("source_file", sort=False):
        group = group.reset_index(drop=True)
        risk = pd.to_numeric(group["event_probability"], errors="coerce").fillna(0).to_numpy()
        for i in range(PERSISTENCE_WINDOWS - 1, len(group)):
            recent = risk[i - PERSISTENCE_WINDOWS + 1:i + 1]
            if not all(recent >= threshold):
                continue
            # One alert per continuous high-risk episode, re-armed after risk falls below 65% of threshold.
            prior_high = i > PERSISTENCE_WINDOWS - 1 and all(
                risk[max(0, i - PERSISTENCE_WINDOWS):i] >= threshold
            )
            if prior_high:
                continue
            row = group.iloc[i]
            alerts.append({
                "source_file": source_file,
                "window_index": int(row.get("window_index", i)),
                "timestamp": row.get("timestamp", ""),
                "severity": row.get("risk_level", "HIGH"),
                "alert_type": "PERSISTENT_PREDICTED_EVENT_RISK",
                "event_probability": float(row["event_probability"]),
                "threshold": threshold,
                "predicted_event": row.get("predicted_event", "Unknown"),
                "health_index": row.get("health_index", None),
                "message": f"Aggregate event risk remained above the validation-derived threshold for {PERSISTENCE_WINDOWS} consecutive windows.",
                "recommended_action": row.get("maintenance_recommendation", "Verify sensor quality and inspect the operating trend."),
                "status": "MODEL-PREDICTED — requires operator verification",
            })
    out = pd.DataFrame(alerts, columns=[
        "source_file", "window_index", "timestamp", "severity", "alert_type",
        "event_probability", "threshold", "predicted_event", "health_index",
        "message", "recommended_action", "status",
    ])
    out.to_csv(OUTPUT_DIR / "maintenance_alerts.csv", index=False)
    print(f"Created {len(out):,} persistent-risk alerts at threshold {threshold:.3f}.")
    print("Alerts are predictions from offline 3W instances, not confirmed failures or live-site alarms.")


if __name__ == "__main__":
    main()
