
from pathlib import Path
import numpy as np
import pandas as pd

from digital_twin_core import ROOT, load_bundle, read_instance, predict_window

DATA_DIR = ROOT / "data" / "3W" / "dataset" / "files"
OUT = ROOT / "outputs" / "sensor_robustness_audit.csv"
MAX_GROUPS = 10


def choose_windows(bundle):
    paths = sorted(DATA_DIR.rglob("*.parquet"))
    if not paths:
        paths = sorted(DATA_DIR.rglob("*.csv"))

    chosen = {}
    for path in paths:
        # In this dataset layout, the parent folder identifies the class.
        group = path.parent.name
        if group in chosen:
            continue
        try:
            df = read_instance(path)
            if not set(bundle.feature_columns).issubset(df.columns):
                continue
            x = df[bundle.feature_columns].tail(bundle.window).copy()
            if len(x) != bundle.window:
                continue
            chosen[group] = (path, x)
        except Exception:
            continue

        if len(chosen) >= MAX_GROUPS:
            break

    if not chosen:
        raise RuntimeError("No complete windows could be loaded.")
    return chosen


def infer(bundle, window):
    result = predict_window(bundle, window)
    probs = np.asarray(result["probabilities"], dtype=float)
    valid = (
        np.isfinite(probs).all()
        and np.isfinite(result["event_risk"])
        and np.isclose(probs.sum(), 1.0, atol=1e-5)
        and (probs >= -1e-8).all()
        and (probs <= 1.0 + 1e-8).all()
    )
    return result, valid


def main():
    bundle = load_bundle()
    rows = []

    for group, (path, base_window) in choose_windows(bundle).items():
        baseline, valid = infer(bundle, base_window)
        print(f"\nGroup {group}: {path.name}")
        print(
            f"Baseline class={baseline['predicted_class']} "
            f"risk={baseline['event_risk']:.5f} valid={valid}"
        )

        for sensor in bundle.feature_columns:
            values = pd.to_numeric(
                base_window[sensor], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan)
            scale = max(float(values.std()), 1e-6)

            cases = {}

            # One missing reading.
            x = base_window.copy()
            x.iloc[-1, x.columns.get_loc(sensor)] = np.nan
            cases["one_missing"] = x

            # Entire channel unavailable.
            x = base_window.copy()
            x[sensor] = np.nan
            cases["sensor_all_missing"] = x

            # Extreme numerical corruption.
            x = base_window.copy()
            x.iloc[-1, x.columns.get_loc(sensor)] = 1e30
            cases["extreme_value"] = x

            # Small and large perturbations relative to observed variability.
            for name, factor in [
                ("small_perturbation", 0.01),
                ("large_perturbation", 3.0),
            ]:
                x = base_window.copy()
                x[sensor] = (
                    pd.to_numeric(x[sensor], errors="coerce")
                    + factor * scale
                )
                cases[name] = x

            for test_name, test_window in cases.items():
                try:
                    result, probs_valid = infer(bundle, test_window)
                    rows.append({
                        "group": group,
                        "source_file": str(path.relative_to(ROOT)),
                        "sensor": sensor,
                        "test": test_name,
                        "baseline_class": baseline["predicted_class"],
                        "test_class": result["predicted_class"],
                        "class_changed": (
                            baseline["predicted_class"]
                            != result["predicted_class"]
                        ),
                        "baseline_risk": baseline["event_risk"],
                        "test_risk": result["event_risk"],
                        "risk_delta": (
                            result["event_risk"] - baseline["event_risk"]
                        ),
                        "probabilities_valid": probs_valid,
                        "error": "",
                    })
                except Exception as exc:
                    rows.append({
                        "group": group,
                        "source_file": str(path.relative_to(ROOT)),
                        "sensor": sensor,
                        "test": test_name,
                        "baseline_class": baseline["predicted_class"],
                        "test_class": None,
                        "class_changed": None,
                        "baseline_risk": baseline["event_risk"],
                        "test_risk": None,
                        "risk_delta": None,
                        "probabilities_valid": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    })

    report = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUT, index=False)

    print("\n=== BATCH ROBUSTNESS SUMMARY ===")
    print(f"Windows tested: {report['group'].nunique()}")
    print(f"Sensor-test cases: {len(report)}")
    print(f"Invalid/error cases: {(~report['probabilities_valid']).sum()}")
    print(f"Class changes: {report['class_changed'].eq(True).sum()}")
    print(
        "Median absolute risk change:",
        round(report["risk_delta"].abs().median(), 6),
    )
    print(
        "95th percentile absolute risk change:",
        round(report["risk_delta"].abs().quantile(0.95), 6),
    )
    print(f"Report saved to: {OUT}")


if __name__ == "__main__":
    main()