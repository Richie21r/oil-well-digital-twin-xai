
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from digital_twin_core import (
    DATA_ROOT,
    MODEL_DIR,
    WINDOW,
    STRIDE,
    FORECAST_HORIZON,
    SEED,
    clean_sensor_frame,
    list_instances,
    read_instance,
    window_summary_features,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
MANIFEST_PATH = OUTPUT_DIR / "split_manifest.json"
REGISTRY_PATH = MODEL_DIR / "best_model.json"
SAVED_PREDICTIONS_PATH = OUTPUT_DIR / "selected_model_test_predictions.csv"
REPORT_PATH = OUTPUT_DIR / "test_reproduction_audit.json"

MAX_WINDOWS_PER_FILE = 12
VAL_TEST_CAP_PER_CLASS = 900
TEST_CAP_SEED = SEED + 3


def build_test_windows(files, features):
    windows, labels, sources, timestamps = [], [], [], []

    for file_no, path in enumerate(files, 1):
        df = read_instance(path)

        if "class" not in df.columns:
            continue

        x = clean_sensor_frame(df, features).to_numpy(dtype=np.float32)
        y = pd.to_numeric(
            df["class"], errors="coerce"
        ).to_numpy(dtype=np.float64, na_value=np.nan)

        starts = np.arange(
            0,
            max(len(x) - WINDOW - FORECAST_HORIZON + 1, 0),
            STRIDE,
            dtype=int,
        )

        if len(starts) > MAX_WINDOWS_PER_FILE:
            take = np.linspace(
                0, len(starts) - 1, MAX_WINDOWS_PER_FILE, dtype=int
            )
            starts = starts[take]

        for start in starts:
            end = int(start + WINDOW)
            target_index = end - 1 + FORECAST_HORIZON
            target = y[target_index]

            if not np.isfinite(target):
                continue

            windows.append(x[start:end])
            labels.append(int(target))
            sources.append(path.relative_to(DATA_ROOT).as_posix())
            timestamps.append(str(df.index[end - 1]))

        if file_no % 200 == 0 or file_no == len(files):
            print(f"Read {file_no:,}/{len(files):,} test files")

    if not windows:
        raise RuntimeError("No test windows were reconstructed.")

    return (
        np.asarray(windows, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        np.asarray(sources, dtype=object),
        np.asarray(timestamps, dtype=object),
    )


def cap_per_class(X, y, sources, timestamps, maximum, seed):
    rng = np.random.default_rng(seed)
    keep = []

    for label in sorted(np.unique(y).tolist()):
        idx = np.flatnonzero(y == label)
        if len(idx) > maximum:
            idx = rng.choice(idx, size=maximum, replace=False)
        keep.extend(idx.tolist())

    keep = np.asarray(sorted(keep), dtype=int)
    return X[keep], y[keep], sources[keep], timestamps[keep]


def main():
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    saved = pd.read_csv(SAVED_PREDICTIONS_PATH)

    if registry["model_type"] != "random_forest":
        raise RuntimeError(
            f"Expected random_forest, found {registry['model_type']}"
        )

    features = registry["feature_columns"]
    classes = [int(c) for c in registry["class_labels"]]

    model_path = MODEL_DIR / registry["artifact"]
    scaler_path = MODEL_DIR / registry["scaler"]

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    test_paths = [DATA_ROOT / p for p in manifest["test"]]
    missing = [str(p) for p in test_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} manifest test files are missing; first: {missing[:5]}"
        )

    X_raw, y, sources, timestamps = build_test_windows(
        test_paths, features
    )

    X_raw, y, sources, timestamps = cap_per_class(
        X_raw, y, sources, timestamps,
        VAL_TEST_CAP_PER_CLASS, TEST_CAP_SEED
    )

    # Apply the existing training-fitted scaler; do not fit a new one.
    X_scaled = scaler.transform(
        X_raw.reshape(-1, len(features))
    ).reshape(X_raw.shape).astype(np.float32)

    supported = np.isin(y, classes)
    X_scaled = X_scaled[supported]
    y = y[supported]
    sources = sources[supported]
    timestamps = timestamps[supported]

    probabilities = model.predict_proba(window_summary_features(X_scaled))
    model_classes = np.asarray(model.classes_, dtype=int)

    # Model class IDs are encoded positions in the training class list.
    full_probabilities = np.zeros(
        (len(X_scaled), len(classes)), dtype=np.float64
    )
    for j, encoded_class in enumerate(model_classes):
        full_probabilities[:, int(encoded_class)] = probabilities[:, j]

    predicted = np.asarray(classes)[full_probabilities.argmax(axis=1)]

    regenerated = pd.DataFrame({
        "source_file": sources,
        "input_window_end_timestamp": timestamps,
        "true_class": y,
        "predicted_class": predicted,
    })

    # Compare by source and timestamp, not by row order alone.
    keys = ["source_file", "input_window_end_timestamp"]
    comparison = regenerated.merge(
        saved[keys + ["true_class", "predicted_class"]],
        on=keys,
        how="outer",
        suffixes=("_new", "_saved"),
        indicator=True,
        validate="one_to_one",
    )

    matched = comparison["_merge"].eq("both")
    same_true = (
        comparison.loc[matched, "true_class_new"]
        == comparison.loc[matched, "true_class_saved"]
    )
    same_pred = (
        comparison.loc[matched, "predicted_class_new"]
        == comparison.loc[matched, "predicted_class_saved"]
    )

    report = {
        "model_type": registry["model_type"],
        "test_manifest_files": len(test_paths),
        "reconstructed_supported_windows": len(regenerated),
        "saved_prediction_rows": len(saved),
        "regenerated_accuracy": float(
            accuracy_score(y, predicted)
        ) if len(y) else None,
        "regenerated_macro_f1": float(
            f1_score(y, predicted, labels=classes,
                     average="macro", zero_division=0)
        ) if len(y) else None,
        "saved_accuracy": float(
            accuracy_score(saved["true_class"], saved["predicted_class"])
        ),
        "rows_matching_source_timestamp": int(matched.sum()),
        "rows_only_in_regenerated": int(
            comparison["_merge"].eq("left_only").sum()
        ),
        "rows_only_in_saved": int(
            comparison["_merge"].eq("right_only").sum()
        ),
        "true_labels_match_on_matched_rows": bool(same_true.all()),
        "predictions_match_on_matched_rows": bool(same_pred.all()),
        "matching_predictions": int(same_pred.sum()),
        "audit_scope": (
            "Loads existing model/scaler and performs inference only. "
            "Does not call fit or overwrite benchmark/prediction files."
        ),
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print(json.dumps(report, indent=2))
    print(f"\nAudit report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
