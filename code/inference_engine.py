"""Offline inference over 3W instances using the selected, version-matched model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from digital_twin_core import (
    DATA_ROOT, OUTPUT_DIR, WINDOW, clean_sensor_frame, list_instances,
    load_bundle, load_sensor_reference, predict_window, read_instance,
    robust_sensor_deviation,
)

MAX_WINDOWS_PER_INSTANCE = 40


def main():
    bundle = load_bundle()
    sensor_reference = load_sensor_reference()
    files = list_instances(DATA_ROOT)
    if not files:
        raise FileNotFoundError(f"No Parquet/CSV instances found in {DATA_ROOT}")
    rows = []
    errors = []
    for file_no, path in enumerate(files, 1):
        try:
            df = read_instance(path)
            if any(c not in df.columns for c in bundle.feature_columns):
                missing = [c for c in bundle.feature_columns if c not in df.columns]
                raise ValueError("missing selected input sensors: " + ", ".join(missing))
            x = clean_sensor_frame(df, bundle.feature_columns)
            starts = np.arange(0, max(len(x) - bundle.window - bundle.horizon + 1, 0), bundle.stride, dtype=int)
            if len(starts) > MAX_WINDOWS_PER_INSTANCE:
                starts = starts[np.linspace(0, len(starts) - 1, MAX_WINDOWS_PER_INSTANCE, dtype=int)]
            for widx, start in enumerate(starts):
                end = int(start + bundle.window)
                raw_window = x.iloc[start:end]
                state = predict_window(bundle, raw_window)
                target_index = end - 1 + bundle.horizon
                try:
                    timestamp = str(df.index[end - 1])
                    target_timestamp = str(df.index[target_index])
                except Exception:
                    timestamp = str(end - 1)
                    target_timestamp = str(target_index)
                last = raw_window.iloc[-1]
                dev = robust_sensor_deviation(last, sensor_reference, bundle.feature_columns)
                top_dev = dev.head(5).to_dict(orient="records")
                rows.append({
                    "asset_id": f"3W_INSTANCE::{path.relative_to(DATA_ROOT).as_posix()}",
                    "asset_type": "offshore oil well process instance",
                    "asset_identity_note": "dataset instance identifier; not a unique verified physical asset identifier",
                    "source_file": path.relative_to(DATA_ROOT).as_posix(),
                    "window_index": widx,
                    "window_start_row": int(start),
                    "window_end_row": int(end - 1),
                    "forecast_horizon_observations": int(bundle.horizon),
                    "timestamp": timestamp,
                    "target_timestamp": target_timestamp,
                    "predicted_class": int(state["predicted_class"]),
                    "predicted_event": state["predicted_event"],
                    "prediction_confidence": state["prediction_confidence"],
                    "event_probability": state["event_risk"],
                    "health_index": state["health_index"],
                    "risk_level": state["risk_level"],
                    "risk_threshold": state["risk_threshold"],
                    "maintenance_recommendation": state["maintenance_recommendation"],
                    "evidence_sensors": ", ".join(state["evidence_sensors"]),
                    "top_sensor_deviations_json": json.dumps(top_dev),
                    "true_class_at_forecast_horizon": int(df["class"].iloc[target_index]) if "class" in df.columns and pd.notna(df["class"].iloc[target_index]) else np.nan,
                    "output_source": "offline 3W inference",
                })
        except Exception as exc:
            errors.append({"file": str(path), "error": str(exc)})
        if file_no % 200 == 0 or file_no == len(files):
            print(f"Inference instances: {file_no:,}/{len(files):,}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if rows:
        states = pd.DataFrame(rows)
        states.to_csv(OUTPUT_DIR / "digital_twin_states.csv", index=False)
        print(f"Saved {len(states):,} windows to {OUTPUT_DIR / 'digital_twin_states.csv'}")
    else:
        raise RuntimeError("No digital-twin states were generated; inspect inference_errors.csv.")
    pd.DataFrame(errors, columns=["file", "error"]).to_csv(OUTPUT_DIR / "inference_errors.csv", index=False)
    print(f"Files with errors: {len(errors):,}")
    print("Reminder: these are predicted event states, not confirmed equipment failures.")


if __name__ == "__main__":
    main()
