
import numpy as np
import pandas as pd

from digital_twin_core import OUTPUT_DIR, load_bundle, predict_window
from sensor_simulator import SensorSimulator


def show_prediction(label, result):
    print(f"\n--- {label} ---")
    print("Predicted event:", result["predicted_event"])
    print(f"Aggregate event risk: {result['event_risk']:.1%}")
    print(f"Health indicator: {result['health_index']:.1f}/100")
    print(f"Confidence: {result['prediction_confidence']:.1%}")

    probs = result["probabilities"]
    labels = result["class_labels"]
    ranking = sorted(
        zip(labels, probs),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    print("Top class probabilities:")
    for cls, probability in ranking[:5]:
        print(f"  Class {cls}: {float(probability):.4f}")


def main():
    bundle = load_bundle()

    path = OUTPUT_DIR / "normal_reference.csv"
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    df["_reference_block"] = df["_reference_block"].astype(str)

    group = df[df["_reference_block"] == "block_0000"].reset_index(drop=True)
    if len(group) < bundle.window:
        raise RuntimeError("block_0000 is shorter than the model window.")

    features = list(bundle.feature_columns)

    reference = group.loc[:bundle.window - 1, features].copy()
    reference = reference.apply(pd.to_numeric, errors="coerce")

    simulator = SensorSimulator(features, seed=20261020)
    simulated = simulator.start(
        "normal",
        window_length=bundle.window,
    )

    if list(simulated.columns) != features:
        raise ValueError("Simulator sensor columns/order differ from the model.")

    simulated = simulated.loc[:, features].apply(
        pd.to_numeric, errors="coerce"
    )

    if not np.isfinite(reference.to_numpy(dtype=float)).all():
        raise ValueError("The reference window contains NaN or infinity.")
    if not np.isfinite(simulated.to_numpy(dtype=float)).all():
        raise ValueError("The simulated window contains NaN or infinity.")

    print("Reference shape:", reference.shape)
    print("Simulated shape:", simulated.shape)

    print("\n=== SENSOR-BY-SENSOR COMPARISON ===")
    rows = []

    for col in features:
        a = reference[col].to_numpy(dtype=float)
        b = simulated[col].to_numpy(dtype=float)
        scale = max(float(np.nanmedian(np.abs(a))), 1.0)

        rows.append({
            "sensor": col,
            "reference_median": float(np.median(a)),
            "simulated_median": float(np.median(b)),
            "reference_min": float(np.min(a)),
            "simulated_min": float(np.min(b)),
            "reference_max": float(np.max(a)),
            "simulated_max": float(np.max(b)),
            "mean_abs_difference": float(np.mean(np.abs(a - b))),
            "difference_over_median_scale": float(
                np.mean(np.abs(a - b)) / scale
            ),
        })

    print(pd.DataFrame(rows).to_string(index=False))

    ref_result = predict_window(bundle, reference)
    sim_result = predict_window(bundle, simulated)

    show_prediction("RAW KNOWN-NORMAL REFERENCE", ref_result)
    show_prediction("SIMULATOR NORMAL SCENARIO", sim_result)

    out = OUTPUT_DIR / "normal_simulator_sensor_comparison.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved comparison to: {out}")


if __name__ == "__main__":
    main()
