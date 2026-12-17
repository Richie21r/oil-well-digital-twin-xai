"""File-level training, model benchmark and sensor-ablation pipeline for 3W.

Models: Random Forest window-statistics baseline, 1D CNN, CNN-LSTM, and a
Transformer encoder. The model chosen for deployment is selected on validation
macro-F1 (event recall and accuracy are reported alongside it), never on test.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

from digital_twin_core import (
    CORE_SENSOR_SET,
    DATA_ROOT,
    EVENT_NAMES,
    FULL_SENSOR_SET,
    FORECAST_HORIZON,
    MODEL_DIR,
    OUTPUT_DIR,
    ROOT,
    SENSOR_UNITS,
    SEED,
    STRIDE,
    WINDOW,
    PositionEmbedding,
    clean_sensor_frame,
    get_event_name,
    list_instances,
    read_instance,
    window_summary_features,
)

TRAIN_CAP_PER_CLASS = 1500
VAL_TEST_CAP_PER_CLASS = 900
MAX_WINDOWS_PER_FILE = 12
MAX_NORMAL_REFERENCE_ROWS = 8000
MAX_NORMAL_ROWS_PER_FILE = 1200
EPOCHS = 14
BATCH_SIZE = 64


def set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def nearest_event_folder(path: Path, data_root: Path) -> str:
    """Use the official 0..9 directory name for stratification when available."""
    current = path.parent
    while current != data_root and data_root in current.parents:
        if current.name.isdigit() and 0 <= int(current.name) <= 9:
            return current.name
        current = current.parent
    return path.parent.relative_to(data_root).as_posix()


def scan_instance_classes(files: list[Path], data_root: Path) -> tuple[dict[Path, set[int]], pd.DataFrame]:
    per_file: dict[Path, set[int]] = {}
    rows = []
    for i, path in enumerate(files, 1):
        try:
            if path.suffix.lower() == ".parquet":
                labels_df = pd.read_parquet(path, columns=["class"])
                row_count = len(labels_df)
            else:
                labels_df = pd.read_csv(path, usecols=["class"])
                row_count = len(labels_df)
            if "class" not in labels_df.columns:
                raise ValueError("required target column `class` is absent")
            values = pd.to_numeric(labels_df["class"], errors="coerce").dropna().astype(int)
            classes = set(values.unique().tolist())
            per_file[path] = classes
            rows.append({
                "relative_file": path.relative_to(data_root).as_posix(),
                "parent_event_folder": nearest_event_folder(path, data_root),
                "rows": int(row_count),
                "class_ids": ",".join(map(str, sorted(classes))),
                "contains_normal": 0 in classes,
                "class_count": len(classes),
                "scan_error": "",
            })
        except Exception as exc:
            rows.append({
                "relative_file": str(path), "parent_event_folder": "unknown",
                "rows": 0, "class_ids": "", "contains_normal": False,
                "class_count": 0, "scan_error": str(exc),
            })
        if i % 200 == 0 or i == len(files):
            print(f"Scanned {i:,}/{len(files):,} source instances", flush=True)
    return per_file, pd.DataFrame(rows)


def file_level_split(files: list[Path], data_root: Path, seed: int = SEED):
    """Stratify by official event-folder and split whole files (never rows/windows)."""
    rng = np.random.default_rng(seed)
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        groups[nearest_event_folder(path, data_root)].append(path)
    train, val, test = [], [], []
    for group_name in sorted(groups):
        group = list(groups[group_name])
        rng.shuffle(group)
        n = len(group)
        if n >= 3:
            n_val = max(1, int(round(n * 0.15)))
            n_test = max(1, int(round(n * 0.15)))
            while n_val + n_test >= n:
                if n_val >= n_test and n_val > 1:
                    n_val -= 1
                elif n_test > 1:
                    n_test -= 1
                else:
                    break
            n_train = n - n_val - n_test
            train.extend(group[:n_train])
            val.extend(group[n_train:n_train + n_val])
            test.extend(group[n_train + n_val:])
        elif n == 2:
            train.append(group[0])
            # A singleton evaluation group is placed in test; if it contains a
            # class absent from training, coverage output will explicitly flag it.
            test.append(group[1])
        elif n == 1:
            train.append(group[0])
    if not val or not test:
        raise RuntimeError("Could not form non-empty train/validation/test file splits.")
    for split_list in (train, val, test):
        rng.shuffle(split_list)
    return {"train": train, "validation": val, "test": test}


def longest_true_run(mask: np.ndarray) -> tuple[int, int] | None:
    idx = np.flatnonzero(mask)
    if not len(idx):
        return None
    starts = np.r_[0, np.flatnonzero(np.diff(idx) > 1) + 1]
    ends = np.r_[starts[1:], len(idx)]
    best = max(zip(starts, ends), key=lambda p: p[1] - p[0])
    run = idx[best[0]:best[1]]
    return int(run[0]), int(run[-1] + 1)


def fit_scaler_and_reference(train_files: list[Path], features: list[str], data_root: Path):
    scaler = StandardScaler()
    fitted = False
    reference_parts = []
    ref_id = 0
    for i, path in enumerate(train_files, 1):
        df = read_instance(path)
        if "class" not in df.columns:
            continue
        x = clean_sensor_frame(df, features)
        values = x.to_numpy(dtype=np.float64, copy=True)
        if len(values):
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite sensor values remain after cleaning: {path}")
            scaler.partial_fit(values)
            fitted = True
        labels = pd.to_numeric(df["class"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        normal_mask = np.isfinite(labels) & (labels == 0)
        run = longest_true_run(normal_mask)
        if run is not None:
            start, end = run
            end = min(end, start + MAX_NORMAL_ROWS_PER_FILE)
            if end - start >= WINDOW:
                ref = x.iloc[start:end].copy()
                ref["_reference_block"] = f"block_{ref_id:04d}"
                ref["_reference_position"] = np.arange(len(ref), dtype=int)
                ref["_source_instance"] = path.relative_to(data_root).as_posix()
                reference_parts.append(ref)
                ref_id += 1
        if i % 250 == 0 or i == len(train_files):
            print(f"Scaler/reference pass: {i:,}/{len(train_files):,} train instances", flush=True)
    if not fitted:
        raise RuntimeError("No usable training sensor rows found to fit the scaler.")
    ref_df = pd.concat(reference_parts, ignore_index=True) if reference_parts else pd.DataFrame()
    if not ref_df.empty and len(ref_df) > MAX_NORMAL_REFERENCE_ROWS:
        keep_blocks = []
        budget = MAX_NORMAL_REFERENCE_ROWS
        for _, grp in ref_df.groupby("_reference_block", sort=True):
            if budget <= 0:
                break
            take = grp.iloc[:budget]
            keep_blocks.append(take)
            budget -= len(take)
        ref_df = pd.concat(keep_blocks, ignore_index=True)
    if len(ref_df) < WINDOW:
        raise RuntimeError(
            "Could not extract a contiguous normal-operation reference segment. "
            "Check that the source directory contains class-0 normal instances."
        )
    return scaler, ref_df


def build_windows(files: list[Path], features: list[str], scaler: StandardScaler,
                  data_root: Path, window: int = WINDOW, stride: int = STRIDE,
                  horizon: int = FORECAST_HORIZON, max_per_file: int = MAX_WINDOWS_PER_FILE):
    windows, labels, source_ids, time_ids = [], [], [], []
    quality_rows = []
    for file_no, path in enumerate(files, 1):
        try:
            df = read_instance(path)
            if "class" not in df.columns:
                continue
            raw_sensor_view = df.loc[:, features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            raw_missing_fraction = float(raw_sensor_view.isna().mean().mean())
            xdf = clean_sensor_frame(df, features)
            xraw = xdf.to_numpy(dtype=np.float32)
            y = pd.to_numeric(df["class"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            # Target is the class `horizon` observations after the end of the
            # input window: a short-horizon event-state forecast, not same-row classification.
            starts = np.arange(0, max(len(xraw) - window - horizon + 1, 0), stride, dtype=int)
            if len(starts) > max_per_file:
                take_idx = np.linspace(0, len(starts) - 1, max_per_file, dtype=int)
                starts = starts[take_idx]
            if len(starts) == 0:
                continue
            index = df.index
            for s in starts:
                e = int(s + window)
                target_index = e - 1 + horizon
                target = y[target_index]
                if not np.isfinite(target):
                    continue
                windows.append(xraw[s:e])
                labels.append(int(target))
                source_ids.append(path.relative_to(data_root).as_posix())
                try:
                    time_ids.append(str(index[e - 1]))
                except Exception:
                    time_ids.append(str(e - 1))
            quality_rows.append({
                "relative_file": path.relative_to(data_root).as_posix(),
                "rows": len(df), "windows_created": len(starts),
                "missing_selected_sensor_fraction": raw_missing_fraction,
                "error": "",
            })
        except Exception as exc:
            quality_rows.append({
                "relative_file": path.relative_to(data_root).as_posix(),
                "rows": 0, "windows_created": 0,
                "missing_selected_sensor_fraction": np.nan, "error": str(exc),
            })
        if file_no % 250 == 0 or file_no == len(files):
            print(f"Windowing: {file_no:,}/{len(files):,} instances", flush=True)
    if not windows:
        raise RuntimeError("No temporal windows were created; verify data path and WINDOW length.")
    return (
        np.asarray(windows, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        np.asarray(source_ids, dtype=object),
        np.asarray(time_ids, dtype=object),
        pd.DataFrame(quality_rows),
    )


def cap_per_class(X, y, source_ids, time_ids, maximum: int, seed: int = SEED):
    rng = np.random.default_rng(seed)
    keep = []
    for label in sorted(np.unique(y).tolist()):
        idx = np.flatnonzero(y == label)
        if len(idx) > maximum:
            idx = rng.choice(idx, size=maximum, replace=False)
        keep.extend(idx.tolist())
    keep = np.asarray(sorted(keep), dtype=int)
    return X[keep], y[keep], source_ids[keep], time_ids[keep]


def encode_supported(y_raw: np.ndarray, classes: list[int]):
    lut = {int(v): i for i, v in enumerate(classes)}
    keep = np.asarray([int(v) in lut for v in y_raw], dtype=bool)
    encoded = np.asarray([lut[int(v)] for v in y_raw[keep]], dtype=np.int32)
    return encoded, keep


def build_neural_model(kind: str, input_shape: tuple[int, int], n_classes: int):
    import tensorflow as tf
    from tensorflow.keras import layers, Model

    inp = layers.Input(shape=input_shape, name="sensor_window")
    x = layers.Dense(64, name="sensor_projection")(inp)
    if kind == "cnn":
        x = layers.Conv1D(64, 5, padding="same", activation="gelu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Conv1D(96, 3, padding="same", activation="gelu")(x)
        x = layers.GlobalAveragePooling1D()(x)
    elif kind == "cnn_lstm":
        x = layers.Conv1D(64, 5, padding="same", activation="gelu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Dropout(0.2)(x)
        x = layers.LSTM(64, dropout=0.15)(x)
    elif kind == "transformer":
        x = PositionEmbedding(name="position_embedding")(x)
        attn = layers.MultiHeadAttention(num_heads=4, key_dim=16, dropout=0.1, name="self_attention")(x, x)
        x = layers.LayerNormalization(epsilon=1e-5)(x + layers.Dropout(0.1)(attn))
        ff = layers.Dense(128, activation="gelu")(x)
        ff = layers.Dropout(0.1)(ff)
        ff = layers.Dense(64)(ff)
        x = layers.LayerNormalization(epsilon=1e-5)(x + ff)
        x = layers.GlobalAveragePooling1D()(x)
    else:
        raise ValueError(f"Unknown neural model type: {kind}")
    x = layers.Dense(64, activation="gelu")(x)
    x = layers.Dropout(0.25)(x)
    out = layers.Dense(n_classes, activation="softmax", name="event_class_probabilities")(x)
    model = Model(inp, out, name=kind)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4 if kind == "transformer" else 1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def model_probabilities(model, kind: str, X: np.ndarray, n_classes: int):
    if kind == "random_forest":
        raw = model.predict_proba(window_summary_features(X))
        p = np.zeros((len(X), n_classes), dtype=np.float64)
        for j, encoded in enumerate(model.classes_):
            p[:, int(encoded)] = raw[:, j]
        return p
    return np.asarray(model.predict(X, batch_size=BATCH_SIZE, verbose=0), dtype=np.float64)


def binary_event_threshold(y_raw: np.ndarray, probs: np.ndarray, classes: list[int]) -> tuple[float, float]:
    if 0 not in classes or probs.ndim != 2:
        return 0.5, 0.0
    normal_idx = classes.index(0)
    risk = 1.0 - probs[:, normal_idx]
    y_event = (np.asarray(y_raw) != 0).astype(int)
    candidates = np.linspace(0.05, 0.95, 19)
    best_thr, best_f1 = 0.5, -1.0
    for thr in candidates:
        score = f1_score(y_event, risk >= thr, zero_division=0)
        if score > best_f1:
            best_thr, best_f1 = float(thr), float(score)
    return best_thr, float(best_f1)


def metrics_from_probs(y_raw: np.ndarray, probs: np.ndarray, classes: list[int]) -> dict[str, float]:
    pred_idx = np.argmax(probs, axis=1)
    true_idx, keep = encode_supported(np.asarray(y_raw), classes)
    if not np.any(keep):
        raise RuntimeError("No labels in this split belong to the model's training classes.")
    pred_idx = pred_idx[keep]
    probs = probs[keep]
    y_raw = np.asarray(y_raw)[keep]
    true_event = (y_raw != 0).astype(int)
    pred_event = np.asarray([classes[i] != 0 for i in pred_idx], dtype=int)
    return {
        "accuracy": float(accuracy_score(true_idx, pred_idx)),
        "balanced_accuracy": float(balanced_accuracy_score(true_idx, pred_idx)),
        "macro_f1": float(f1_score(true_idx, pred_idx, labels=np.arange(len(classes)), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(true_idx, pred_idx, average="weighted", zero_division=0)),
        "event_precision": float(precision_score(true_event, pred_event, zero_division=0)),
        "event_recall": float(recall_score(true_event, pred_event, zero_division=0)),
        "event_f1": float(f1_score(true_event, pred_event, zero_division=0)),
        "n_scored": int(len(true_idx)),
    }


def write_classification_artifacts(prefix: str, y_raw: np.ndarray, probs: np.ndarray, classes: list[int]):
    keep = np.asarray([int(v) in {int(c) for c in classes} for v in y_raw], dtype=bool)
    y_raw = np.asarray(y_raw)[keep]
    probs = probs[keep]
    lut = {int(v): i for i, v in enumerate(classes)}
    y_idx = np.asarray([lut[int(v)] for v in y_raw], dtype=int)
    pred_idx = probs.argmax(axis=1)
    target_names = [get_event_name(c) for c in classes]
    report = classification_report(
        y_idx, pred_idx, labels=np.arange(len(classes)), target_names=target_names,
        output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(OUTPUT_DIR / f"per_class_{prefix}.csv", index=True)
    cm = confusion_matrix(y_idx, pred_idx, labels=np.arange(len(classes)))
    pd.DataFrame(cm, index=target_names, columns=target_names).to_csv(OUTPUT_DIR / f"confusion_{prefix}.csv")


def sample_support_report(split_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], classes: list[int]) -> pd.DataFrame:
    rows = []
    for split_name, (_, y, _, _) in split_data.items():
        counts = Counter(map(int, y.tolist()))
        for class_id in classes:
            rows.append({
                "split": split_name,
                "class_id": class_id,
                "class_name": get_event_name(class_id),
                "window_count": int(counts.get(class_id, 0)),
            })
    return pd.DataFrame(rows)


def main():
    global WINDOW, STRIDE, FORECAST_HORIZON, MAX_WINDOWS_PER_FILE, EPOCHS, TRAIN_CAP_PER_CLASS, VAL_TEST_CAP_PER_CLASS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--horizon", type=int, default=FORECAST_HORIZON, help="Number of observations after each input window to forecast.")
    parser.add_argument("--max-windows-per-file", type=int, default=MAX_WINDOWS_PER_FILE)
    parser.add_argument("--train-cap-per-class", type=int, default=TRAIN_CAP_PER_CLASS)
    parser.add_argument("--val-test-cap-per-class", type=int, default=VAL_TEST_CAP_PER_CLASS)
    parser.add_argument("--skip-core-ablation", action="store_true", help="Skip training the compact sensor-set ablation.")
    args = parser.parse_args()

    WINDOW = int(args.window)
    STRIDE = int(args.stride)
    FORECAST_HORIZON = int(args.horizon)
    MAX_WINDOWS_PER_FILE = int(args.max_windows_per_file)
    EPOCHS = int(args.epochs)
    TRAIN_CAP_PER_CLASS = int(args.train_cap_per_class)
    VAL_TEST_CAP_PER_CLASS = int(args.val_test_cap_per_class)
    set_seeds(args.seed)
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError("TensorFlow is required for the CNN, CNN-LSTM and Transformer benchmark. Install requirements.txt first.") from exc

    data_root = args.data_root.resolve()
    files = list_instances(data_root)
    if not files:
        raise FileNotFoundError(
            f"No 3W Parquet instances found under {data_root}. Place official 3W files in data/3W/dataset/files."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 76)
    print("OIL & GAS WELL DIGITAL TWIN — RESEARCH MODEL BENCHMARK")
    print("=" * 76)
    print(f"Data root: {data_root}")
    print(f"Source instances: {len(files):,}")
    print(f"Window={WINDOW}, stride={STRIDE}, forecast horizon={FORECAST_HORIZON} observations, max windows per instance={MAX_WINDOWS_PER_FILE}")
    print("Target: class at the future horizon. This is short-horizon event-state forecasting, not remaining-useful-life estimation.")

    # Use only sensor tags explicitly registered in the project config. Fail if
    # the selected data version silently changes the schema.
    sample = read_instance(files[0])
    features_full = [c for c in FULL_SENSOR_SET if c in sample.columns]
    missing_full = [c for c in FULL_SENSOR_SET if c not in sample.columns]
    if missing_full:
        raise RuntimeError(
            "The selected 3W schema is missing required configured sensors: " + ", ".join(missing_full)
        )
    features_core = [c for c in CORE_SENSOR_SET if c in sample.columns]
    print(f"Critical candidate sensor set: {len(features_full)} tags")
    print(f"Compact ablation sensor set: {len(features_core)} tags")
    print("Excluded from features: class (target), state (operational label), timestamps and file metadata")

    file_classes, scan_report = scan_instance_classes(files, data_root)
    scan_report.to_csv(OUTPUT_DIR / "instance_scan.csv", index=False)
    usable_files = [f for f in files if f in file_classes and file_classes[f]]
    splits = file_level_split(usable_files, data_root, args.seed)
    split_manifest = {
        name: [p.relative_to(data_root).as_posix() for p in paths]
        for name, paths in splits.items()
    }
    (OUTPUT_DIR / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    print("\nFile-level split:")
    for name, split_files in splits.items():
        labels = set().union(*(file_classes.get(p, set()) for p in split_files))
        print(f"  {name:10s}: {len(split_files):5d} files; observed labels={sorted(labels)}")

    scaler_full, normal_ref = fit_scaler_and_reference(splits["train"], features_full, data_root)
    joblib.dump(scaler_full, MODEL_DIR / "scaler_full.joblib")
    reference_features = normal_ref[features_full]
    reference_stats = {
        "source": "training-file class-0 normal-operation observations",
        "units": {k: SENSOR_UNITS.get(k, "unknown") for k in features_full},
        "median": {c: float(reference_features[c].median()) for c in features_full},
        "q25": {c: float(reference_features[c].quantile(0.25)) for c in features_full},
        "q75": {c: float(reference_features[c].quantile(0.75)) for c in features_full},
        "iqr": {c: float(reference_features[c].quantile(0.75) - reference_features[c].quantile(0.25)) for c in features_full},
        "q025": {c: float(reference_features[c].quantile(0.025)) for c in features_full},
        "q975": {c: float(reference_features[c].quantile(0.975)) for c in features_full},
    }
    (OUTPUT_DIR / "sensor_reference.json").write_text(json.dumps(reference_stats, indent=2), encoding="utf-8")
    normal_ref.to_csv(OUTPUT_DIR / "normal_reference.csv", index=False)

    # Window generation is performed separately for each file split. Thus no
    # overlapping windows from the same file appear in multiple sets.
    all_window_data = {}
    quality_reports = []
    for split_name in ("train", "validation", "test"):
        X, y, src, ts, q = build_windows(
            splits[split_name], features_full, scaler_full, data_root,
            window=WINDOW, stride=STRIDE, horizon=FORECAST_HORIZON, max_per_file=MAX_WINDOWS_PER_FILE,
        )
        q.insert(0, "split", split_name)
        quality_reports.append(q)
        cap = TRAIN_CAP_PER_CLASS if split_name == "train" else VAL_TEST_CAP_PER_CLASS
        X, y, src, ts = cap_per_class(X, y, src, ts, cap, args.seed + {"train": 1, "validation": 2, "test": 3}[split_name])
        all_window_data[split_name] = (X, y, src, ts)
        print(f"{split_name.title():10s} windows after class cap: {len(y):,}; classes={sorted(set(y.tolist()))}")
    pd.concat(quality_reports, ignore_index=True).to_csv(OUTPUT_DIR / "data_quality_by_instance.csv", index=False)

    ytr_raw = all_window_data["train"][1]
    classes = sorted(set(map(int, ytr_raw.tolist())))
    if 0 not in classes:
        raise RuntimeError("Normal-operation label 0 is missing from training windows; cannot calculate event risk.")
    class_to_idx = {int(label): i for i, label in enumerate(classes)}
    print(f"\nTraining label set ({len(classes)}): {classes}")
    if len(classes) < 2:
        raise RuntimeError("At least two target classes are required for classification.")

    # Make training and evaluation data for the full candidate set.
    full_data = {}
    for split_name, (Xraw, yraw, src, ts) in all_window_data.items():
        z = scaler_full.transform(Xraw.reshape(-1, len(features_full))).reshape(Xraw.shape).astype(np.float32)
        full_data[split_name] = (z, yraw, src, ts)
    all_observed_labels = sorted(set().union(*(set(map(int, item[1].tolist())) for item in all_window_data.values())))
    support = sample_support_report(all_window_data, all_observed_labels)
    support.to_csv(OUTPUT_DIR / "class_coverage.csv", index=False)

    # Label support in validation/test can differ for extremely rare transient
    # classes. Those unsupported rows are excluded from model metrics and are
    # reported below; the split is never silently remapped.
    for split_name in ("validation", "test"):
        split_labels = set(map(int, full_data[split_name][1].tolist()))
        unseen = sorted(split_labels - set(classes))
        supported = sorted(split_labels.intersection(set(classes)))
        if not supported:
            raise RuntimeError(f"No {split_name} windows use a class present in training. Recheck source-instance split and label support.")
        if unseen:
            print(f"WARNING: {split_name} includes labels absent in training: {unseen}. These are not scoreable and will be counted explicitly.")

    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow={tf.__version__}; GPU devices={len(gpus)}")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass

    candidate_rows = []
    model_artifacts: dict[str, dict] = {}
    # Trivial majority-class reference. It is reported but never considered as
    # the deployable model; it helps expose accuracy inflation under imbalance.
    y_train_for_baseline, _ = encode_supported(full_data["train"][1], classes)
    majority_idx = int(np.bincount(y_train_for_baseline, minlength=len(classes)).argmax())
    baseline_val_raw = full_data["validation"][1]
    baseline_test_raw = full_data["test"][1]
    _, baseline_val_keep = encode_supported(baseline_val_raw, classes)
    _, baseline_test_keep = encode_supported(baseline_test_raw, classes)
    baseline_val_probs = np.zeros((int(baseline_val_keep.sum()), len(classes)), dtype=float)
    baseline_test_probs = np.zeros((int(baseline_test_keep.sum()), len(classes)), dtype=float)
    baseline_val_probs[:, majority_idx] = 1.0
    baseline_test_probs[:, majority_idx] = 1.0
    baseline_val_metrics = metrics_from_probs(baseline_val_raw[baseline_val_keep], baseline_val_probs, classes)
    baseline_test_metrics = metrics_from_probs(baseline_test_raw[baseline_test_keep], baseline_test_probs, classes)
    candidate_rows.append({
        "model": "majority_baseline", "sensor_set": "none", "feature_count": 0,
        "artifact": "none (diagnostic only)", "risk_threshold_from_validation": np.nan,
        "validation_event_f1_at_threshold": np.nan,
        **{f"val_{k}": v for k, v in baseline_val_metrics.items()},
        **{f"test_{k}": v for k, v in baseline_test_metrics.items()},
    })
    print(f"Majority baseline ({classes[majority_idx]}): val acc={baseline_val_metrics['accuracy']:.4f}, "
          f"test acc={baseline_test_metrics['accuracy']:.4f}, test macro-F1={baseline_test_metrics['macro_f1']:.4f}")

    for kind in ("random_forest", "cnn", "cnn_lstm", "transformer"):
        print(f"\n--- Training {kind} on critical sensor set ({len(features_full)} channels) ---", flush=True)
        X_train, y_train_raw, _, _ = full_data["train"]
        X_val, y_val_raw, _, _ = full_data["validation"]
        X_test, y_test_raw, _, _ = full_data["test"]
        y_train, _ = encode_supported(y_train_raw, classes)
        y_val, val_keep = encode_supported(y_val_raw, classes)
        y_test, test_keep = encode_supported(y_test_raw, classes)
        X_val_scored = X_val[val_keep]
        X_test_scored = X_test[test_keep]
        y_val_raw_scored = y_val_raw[val_keep]
        y_test_raw_scored = y_test_raw[test_keep]
        artifact_name = f"{kind}_full.joblib" if kind == "random_forest" else f"{kind}_full.keras"
        artifact_path = MODEL_DIR / artifact_name
        if kind == "random_forest":
            Xtr_model = window_summary_features(X_train)
            model = RandomForestClassifier(
                n_estimators=140, max_depth=22, min_samples_leaf=2,
                max_features="sqrt", class_weight="balanced_subsample",
                random_state=args.seed, n_jobs=-1,
            )
            model.fit(Xtr_model, y_train)
            joblib.dump(model, artifact_path)
        else:
            tf.keras.backend.clear_session()
            model = build_neural_model(kind, (WINDOW, len(features_full)), len(classes))
            counts = np.bincount(y_train, minlength=len(classes)).astype(float)
            class_weight = {i: float(len(y_train) / (len(classes) * max(counts[i], 1.0))) for i in range(len(classes))}
            callbacks = [
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5, min_lr=1e-6, verbose=1),
            ]
            hist = model.fit(
                X_train, y_train, validation_data=(X_val_scored, y_val),
                epochs=EPOCHS, batch_size=BATCH_SIZE, class_weight=class_weight,
                callbacks=callbacks, shuffle=True, verbose=2,
            )
            pd.DataFrame(hist.history).to_csv(OUTPUT_DIR / f"training_history_{kind}_full.csv", index=False)
            model.save(artifact_path)
        val_probs_all = model_probabilities(model, kind, X_val_scored, len(classes))
        test_probs_all = model_probabilities(model, kind, X_test_scored, len(classes))
        val_metrics = metrics_from_probs(y_val_raw_scored, val_probs_all, classes)
        test_metrics = metrics_from_probs(y_test_raw_scored, test_probs_all, classes)
        risk_thr, val_event_f1 = binary_event_threshold(y_val_raw_scored, val_probs_all, classes)
        row = {
            "model": kind, "sensor_set": "critical-20", "feature_count": len(features_full),
            "artifact": artifact_name, "risk_threshold_from_validation": risk_thr,
            "validation_event_f1_at_threshold": val_event_f1,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        }
        candidate_rows.append(row)
        model_artifacts[kind] = {
            "model_type": kind, "artifact": artifact_name, "scaler": "scaler_full.joblib",
            "feature_columns": features_full, "feature_set": "full", "risk_threshold": risk_thr,
            "validation_macro_f1": val_metrics["macro_f1"], "validation_accuracy": val_metrics["accuracy"],
            "test_probabilities": test_probs_all, "test_y_raw": y_test_raw_scored,
            "test_source_ids": full_data["test"][2][test_keep],
            "test_time_ids": full_data["test"][3][test_keep],
        }
        write_classification_artifacts(f"{kind}_full_test", y_test_raw_scored, test_probs_all, classes)
        print(
            f"{kind:14s} val macro-F1={val_metrics['macro_f1']:.4f} | val acc={val_metrics['accuracy']:.4f} | "
            f"test macro-F1={test_metrics['macro_f1']:.4f} | test acc={test_metrics['accuracy']:.4f} | "
            f"event F1={test_metrics['event_f1']:.4f}"
        )
        del model, val_probs_all, test_probs_all
        gc.collect()
        tf.keras.backend.clear_session()

    # Pick a model based solely on validation macro-F1, with validation accuracy
    # as a tie-breaker. This avoids selecting a majority-class predictor solely
    # because the normal/event distribution inflates raw accuracy.
    best_full_kind = sorted(
        model_artifacts,
        key=lambda k: (model_artifacts[k]["validation_macro_f1"], model_artifacts[k]["validation_accuracy"]),
        reverse=True,
    )[0]
    chosen_model = best_full_kind
    candidates_for_selection = [
        {"name": k, "feature_set": "full", "model_type": k,
         "validation_macro_f1": v["validation_macro_f1"], "validation_accuracy": v["validation_accuracy"]}
        for k, v in model_artifacts.items()
    ]

    # Sensor ablation: rerun the best full-sensor architecture on the compact
    # 12-channel subset using its own training-only scaler.
    if not args.skip_core_ablation:
        print(f"\n--- Sensor ablation: refitting {best_full_kind} on {len(features_core)} core sensors ---", flush=True)
        scaler_core, _ = fit_scaler_and_reference(splits["train"], features_core, data_root)
        joblib.dump(scaler_core, MODEL_DIR / "scaler_core.joblib")
        core_data = {}
        for split_name, (Xfull_raw, yraw, src, ts) in all_window_data.items():
            idx = [features_full.index(c) for c in features_core]
            Xcore_raw = Xfull_raw[:, :, idx]
            z = scaler_core.transform(Xcore_raw.reshape(-1, len(features_core))).reshape(Xcore_raw.shape).astype(np.float32)
            core_data[split_name] = (z, yraw, src, ts)
        X_train, ytrraw, _, _ = core_data["train"]
        X_val, yvalraw, _, _ = core_data["validation"]
        X_test, ytestraw, _, _ = core_data["test"]
        ytr, _ = encode_supported(ytrraw, classes)
        yv, kv = encode_supported(yvalraw, classes)
        yt, kt = encode_supported(ytestraw, classes)
        Xv = X_val[kv]
        Xt = X_test[kt]
        yvraw_s = yvalraw[kv]
        yt_raw_s = ytestraw[kt]
        core_kind = best_full_kind
        core_artifact = f"{core_kind}_core.joblib" if core_kind == "random_forest" else f"{core_kind}_core.keras"
        core_path = MODEL_DIR / core_artifact
        if core_kind == "random_forest":
            core_model = RandomForestClassifier(
                n_estimators=140, max_depth=22, min_samples_leaf=2,
                max_features="sqrt", class_weight="balanced_subsample",
                random_state=args.seed, n_jobs=-1,
            )
            core_model.fit(window_summary_features(X_train), ytr)
            joblib.dump(core_model, core_path)
        else:
            tf.keras.backend.clear_session()
            core_model = build_neural_model(core_kind, (WINDOW, len(features_core)), len(classes))
            counts = np.bincount(ytr, minlength=len(classes)).astype(float)
            class_weight = {i: float(len(ytr) / (len(classes) * max(counts[i], 1.0))) for i in range(len(classes))}
            core_model.fit(
                X_train, ytr, validation_data=(Xv, yv), epochs=EPOCHS, batch_size=BATCH_SIZE,
                class_weight=class_weight,
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
                    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5, min_lr=1e-6, verbose=1),
                ], shuffle=True, verbose=2,
            )
            core_model.save(core_path)
        vp = model_probabilities(core_model, core_kind, Xv, len(classes))
        tp = model_probabilities(core_model, core_kind, Xt, len(classes))
        vm = metrics_from_probs(yvraw_s, vp, classes)
        tm = metrics_from_probs(yt_raw_s, tp, classes)
        core_thr, core_event_f1 = binary_event_threshold(yvraw_s, vp, classes)
        candidate_rows.append({
            "model": core_kind, "sensor_set": "compact-core-12", "feature_count": len(features_core),
            "artifact": core_artifact, "risk_threshold_from_validation": core_thr,
            "validation_event_f1_at_threshold": core_event_f1,
            **{f"val_{k}": v for k, v in vm.items()},
            **{f"test_{k}": v for k, v in tm.items()},
        })
        core_candidate = {
            "name": core_kind + "_core", "feature_set": "core", "model_type": core_kind,
            "validation_macro_f1": vm["macro_f1"], "validation_accuracy": vm["accuracy"],
        }
        candidates_for_selection.append(core_candidate)
        model_artifacts[core_kind + "_core"] = {
            "model_type": core_kind, "artifact": core_artifact, "scaler": "scaler_core.joblib",
            "feature_columns": features_core, "feature_set": "core", "risk_threshold": core_thr,
            "validation_macro_f1": vm["macro_f1"], "validation_accuracy": vm["accuracy"],
            "test_probabilities": tp, "test_y_raw": yt_raw_s,
            "test_source_ids": all_window_data["test"][2][kt],
            "test_time_ids": all_window_data["test"][3][kt],
        }
        write_classification_artifacts(f"{core_kind}_core_test", yt_raw_s, tp, classes)
        print(
            f"core ablation ({core_kind}) val macro-F1={vm['macro_f1']:.4f} | val acc={vm['accuracy']:.4f} | "
            f"test macro-F1={tm['macro_f1']:.4f} | test acc={tm['accuracy']:.4f} | event F1={tm['event_f1']:.4f}"
        )
        del core_model, vp, tp
        gc.collect()
        tf.keras.backend.clear_session()

    selected = sorted(
        candidates_for_selection,
        key=lambda r: (r["validation_macro_f1"], r["validation_accuracy"]),
        reverse=True,
    )[0]
    selected_key = selected["name"]
    selected_info = model_artifacts[selected_key]
    best_registry = {
        "project_title": "Multimodal AI Framework for Predictive Maintenance of Critical Assets in the Oil & Gas Industry",
        "model_type": selected_info["model_type"],
        "artifact": selected_info["artifact"],
        "scaler": selected_info["scaler"],
        "feature_columns": selected_info["feature_columns"],
        "feature_set": selected_info["feature_set"],
        "class_labels": classes,
        "class_names": {str(c): get_event_name(c) for c in classes},
        "window": WINDOW,
        "stride": STRIDE,
        "forecast_horizon": FORECAST_HORIZON,
        "target_definition": f"class label {FORECAST_HORIZON} observations after the final row of each {WINDOW}-observation input window",
        "risk_definition": "1 - predicted probability of class 0 (normal operation)",
        "risk_threshold": selected_info["risk_threshold"],
        "selection_rule": "Highest validation macro-F1; validation accuracy breaks ties. Test metrics were not used for selection.",
        "selected_validation_macro_f1": selected_info["validation_macro_f1"],
        "selected_validation_accuracy": selected_info["validation_accuracy"],
        "normal_reference_path": "outputs/normal_reference.csv",
        "sensor_reference_path": "outputs/sensor_reference.json",
        "source_dataset": "Petrobras 3W Dataset 2.0.0",
        "validation_note": "File-level split prevents windows from the same instance appearing across splits; it does not by itself guarantee well-level generalization.",
        "synthetic_feed_note": "Dashboard feed is a scenario-perturbed replay for demonstration, not live field telemetry.",
        "image_branch_status": "Not trained/fused: 3W does not provide timestamp-matched image/thermal records.",
    }
    (MODEL_DIR / "best_model.json").write_text(json.dumps(best_registry, indent=2), encoding="utf-8")

    metrics_df = pd.DataFrame(candidate_rows)
    metrics_df.sort_values(["val_macro_f1", "val_accuracy"], ascending=False).to_csv(OUTPUT_DIR / "benchmark_metrics.csv", index=False)
    metrics_df.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    (OUTPUT_DIR / "model_selection.json").write_text(json.dumps({
        "selected_candidate": selected,
        "all_candidates_ranked_by_validation": sorted(candidates_for_selection, key=lambda r: (r["validation_macro_f1"], r["validation_accuracy"]), reverse=True),
        "test_metrics_are_reported_not_used_for_selection": True,
    }, indent=2), encoding="utf-8")

    # Persist final test predictions from the selected artifact for traceability.
    selected_probs = selected_info["test_probabilities"]
    selected_y = selected_info["test_y_raw"]
    y_hat = np.asarray(classes)[selected_probs.argmax(axis=1)]
    normal_idx = classes.index(0)
    prediction_frame = pd.DataFrame({
        "source_file": selected_info["test_source_ids"],
        "input_window_end_timestamp": selected_info["test_time_ids"],
        "forecast_horizon_observations": FORECAST_HORIZON,
        "true_class": selected_y.astype(int),
        "predicted_class": y_hat.astype(int),
        "true_event_name": [get_event_name(c) for c in selected_y],
        "predicted_event_name": [get_event_name(c) for c in y_hat],
        "prediction_confidence": selected_probs.max(axis=1),
        "event_risk": 1.0 - selected_probs[:, normal_idx],
    })
    prediction_frame.to_csv(OUTPUT_DIR / "selected_model_test_predictions.csv", index=False)
    print("\n" + "=" * 76)
    print("BENCHMARK COMPLETE")
    print("=" * 76)
    print(f"Selected model: {selected['name']} | validation macro-F1={selected['validation_macro_f1']:.4f} | validation accuracy={selected['validation_accuracy']:.4f}")
    print(f"Selected artifact registry: {MODEL_DIR / 'best_model.json'}")
    print(f"Comparison table: {OUTPUT_DIR / 'benchmark_metrics.csv'}")
    print("Important: use the test columns in benchmark_metrics.csv as the only final test evidence; do not claim metrics before this run completes.")


if __name__ == "__main__":
    main()
