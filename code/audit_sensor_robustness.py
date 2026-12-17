
from pathlib import Path
import numpy as np
import pandas as pd

from digital_twin_core import (
    ROOT,
    load_bundle,
    read_instance,
    predict_window,
)

DATA_DIR = ROOT / "data" / "3W" / "dataset" / "files"


def summarize(name, bundle, window, baseline=None):
    try:
        result = predict_window(bundle, window)
        probs = np.asarray(result["probabilities"], dtype=float)
        risk = float(result["event_risk"])

        valid = (
            np.isfinite(probs).all()
            and np.isfinite(risk)
            and np.isclose(probs.sum(), 1.0, atol=1e-5)
            and np.all(probs >= -1e-8)
            and np.all(probs <= 1.0 + 1e-8)
        )

        delta = (
            risk - baseline["event_risk"]
            if baseline is not None else 0.0
        )
        same_class = (
            result["predicted_class"] == baseline["predicted_class"]
            if baseline is not None else True
        )

        print(
            f"{name:24} "
            f"valid={str(valid):5} "
            f"class={result['predicted_class']:>3} "
            f"risk={risk:.5f} "
            f"delta={delta:+.5f} "
            f"class_unchanged={same_class}"
        )
        return result
    except Exception as exc:
        print(f"{name:24} ERROR: {type(exc).__name__}: {exc}")
        return None


def main():
    bundle = load_bundle()
    paths = sorted(DATA_DIR.rglob("*.parquet"))
    if not paths:
        paths = sorted(DATA_DIR.rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No dataset files found in {DATA_DIR}")

    baseline_window = None
    source = None

    for path in paths:
        try:
            df = read_instance(path)
            if not set(bundle.feature_columns).issubset(df.columns):
                continue

            candidate = df[bundle.feature_columns].tail(bundle.window)
            if len(candidate) == bundle.window:
                baseline_window = candidate.copy()
                source = path
                break
        except Exception:
            continue

    if baseline_window is None:
        raise RuntimeError("Could not find a complete sensor window.")

    print(f"Model: {bundle.model_type}")
    print(f"Source: {source.name}")
    print(f"Window shape: {baseline_window.shape}")
    print(f"Threshold: {bundle.risk_threshold:.3f}")
    print("\nTest results:")
    base = summarize("Baseline", bundle, baseline_window)
    if base is None:
        raise RuntimeError("Baseline inference failed.")

    # Each test starts from the same baseline window.
    missing = baseline_window.copy()
    missing.iloc[-1, 0] = np.nan
    summarize("One missing value", bundle, missing, base)

    infinite = baseline_window.copy()
    infinite.iloc[-1, 0] = np.inf
    summarize("Infinite value", bundle, infinite, base)

    extreme = baseline_window.copy()
    extreme.iloc[-1, 0] = 1e30
    summarize("Extreme value", bundle, extreme, base)

    all_missing = baseline_window.copy()
    all_missing.iloc[:, 0] = np.nan
    summarize("One sensor all missing", bundle, all_missing, base)

    small = baseline_window.copy()
    col = bundle.feature_columns[0]
    scale = max(float(baseline_window[col].std()), 1e-6)
    small[col] += 0.01 * scale
    summarize("Small perturbation", bundle, small, base)

    large = baseline_window.copy()
    large[col] += 3.0 * scale
    summarize("Large perturbation", bundle, large, base)

    print("\nNo training or benchmark files are written by this script.")


if __name__ == "__main__":
    main()
