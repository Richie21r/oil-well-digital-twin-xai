
from pathlib import Path

import numpy as np
import pandas as pd

from digital_twin_core import OUTPUT_DIR, load_bundle, predict_window
from sensor_simulator import SensorSimulator


def main():
    bundle = load_bundle()
    reference_path = OUTPUT_DIR / "normal_reference.csv"

    if not reference_path.exists():
        raise FileNotFoundError(reference_path)

    df = pd.read_csv(reference_path)
    required = bundle.feature_columns + ["_reference_block"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing reference columns: {missing}")

    print("\n=== NORMAL REFERENCE DATA QUALITY ===")
    for tag in bundle.feature_columns:
        s = pd.to_numeric(df[tag], errors="coerce")
        s = s.replace([np.inf, -np.inf], np.nan).dropna()
        if s.empty:
            print(f"{tag:18s} NO VALID VALUES")
            continue
        print(
            f"{tag:18s} min={s.min():.5g} "
            f"median={s.median():.5g} max={s.max():.5g} "
            f"negative={(s < 0).mean() * 100:.1f}%"
        )

    # Test multiple windows from separate known-normal data blocks.
    normal_rows = []
    window = bundle.window
    horizon = bundle.horizon

    for block_id, group in df.groupby("_reference_block", sort=True):
        group = group.reset_index(drop=True)
        max_start = len(group) - window - horizon
        if max_start < 0:
            continue

        starts = np.linspace(
            0, max_start, num=min(8, max_start + 1), dtype=int
        )
        for start in sorted(set(starts.tolist())):
            raw_window = group.loc[
                start:start + window - 1, bundle.feature_columns
            ]
            result = predict_window(bundle, raw_window)
            normal_rows.append({
                "block": str(block_id),
                "start": int(start),
                "risk": result["event_risk"],
                "predicted_class": result["predicted_class"],
                "predicted_event": result["predicted_event"],
                "confidence": result["prediction_confidence"],
                "normal_probability": result["probabilities"][
                    result["class_labels"].index(0)
                ],
            })

    results = pd.DataFrame(normal_rows)
    print("\n=== MODEL ON KNOWN-NORMAL REFERENCE WINDOWS ===")

    if results.empty:
        print("No sufficiently long normal blocks were found.")
    else:
        print(results.to_string(index=False))
        print("\n=== SUMMARY ===")
        print(f"Windows tested: {len(results)}")
        print(f"Predicted normal: {(results.predicted_class == 0).mean():.1%}")
        print(f"Median event risk: {results.risk.median():.1%}")
        print(f"95th-percentile risk: {results.risk.quantile(0.95):.1%}")
        print(f"Risk above threshold: {(results.risk >= bundle.risk_threshold).mean():.1%}")

        results.to_csv(
            OUTPUT_DIR / "normal_reference_prediction_audit.csv",
            index=False,
        )

    # Also verify a fresh simulator window.
    print("\n=== FRESH SIMULATOR WINDOW ===")
    simulator = SensorSimulator(bundle.feature_columns, seed=20261020)
    sample = simulator.start("normal", window_length=bundle.window)
    prediction = predict_window(bundle, sample)

    print("Scenario: Normal reference replay")
    print("Predicted event:", prediction["predicted_event"])
    print(f"Event risk: {prediction['event_risk']:.1%}")
    print(f"Health indicator: {prediction['health_index']:.1f}/100")
    print(f"Confidence: {prediction['prediction_confidence']:.1%}")
    print("Sensor window shape:", sample.shape)


if __name__ == "__main__":
    main()
