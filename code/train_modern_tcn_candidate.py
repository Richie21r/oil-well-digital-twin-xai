
"""ModernTCN-inspired candidate for Oil & Gas Digital Twin V2.

This is a custom Keras adaptation using large-kernel separable temporal
convolutions. It is NOT the official ModernTCN implementation.
"""
from pathlib import Path
import gc
import json

import joblib
import numpy as np
import pandas as pd

import train_and_benchmark as bench
from digital_twin_core import (
    DATA_ROOT,
    FULL_SENSOR_SET,
    MODEL_DIR,
    OUTPUT_DIR,
    SEED,
)

MODEL_NAME = "modern_tcn_inspired"
ARTIFACT_NAME = f"{MODEL_NAME}_full.keras"
EPOCHS = 14
BATCH_SIZE = 64


def build_model(input_shape, n_classes):
    import tensorflow as tf
    from tensorflow.keras import Model, layers

    inp = layers.Input(shape=input_shape, name="sensor_window")
    x = layers.Conv1D(64, 1, padding="same")(inp)

    # Multi-scale temporal receptive fields and residual channel mixing.
    for kernel in (31, 15, 7):
        skip = x

        x = layers.SeparableConv1D(
            64, kernel_size=kernel, padding="same", use_bias=False
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("gelu")(x)

        x = layers.Conv1D(128, 1, activation="gelu")(x)
        x = layers.Dropout(0.10)(x)
        x = layers.Conv1D(64, 1, use_bias=False)(x)
        x = layers.BatchNormalization()(x)

        x = layers.Add()([skip, x])
        x = layers.Activation("gelu")(x)

    avg = layers.GlobalAveragePooling1D()(x)
    mx = layers.GlobalMaxPooling1D()(x)
    x = layers.Concatenate()([avg, mx])
    x = layers.Dense(96, activation="gelu")(x)
    x = layers.Dropout(0.25)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)

    model = Model(inp, out, name=MODEL_NAME)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    import tensorflow as tf

    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    root = Path(DATA_ROOT).resolve()
    manifest_path = OUTPUT_DIR / "split_manifest.json"
    registry_path = MODEL_DIR / "best_model.json"
    scaler_path = MODEL_DIR / "scaler_full.joblib"

    for path in (manifest_path, registry_path, scaler_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Complete the V2 benchmark first."
            )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    registry = json.loads(registry_path.read_text(encoding="utf-8"))

    # Reuse the existing benchmark's temporal settings.
    bench.WINDOW = int(registry["window"])
    bench.STRIDE = int(registry.get("stride", 10))
    bench.FORECAST_HORIZON = int(
        registry.get("forecast_horizon", 15)
    )

    splits = {
        name: [root / p for p in manifest[name]]
        for name in ("train", "validation", "test")
    }

    missing = [
        str(p)
        for paths in splits.values()
        for p in paths
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Saved split references a missing file: {missing[0]}"
        )

    sample = bench.read_instance(splits["train"][0])
    features = [f for f in FULL_SENSOR_SET if f in sample.columns]

    if features != list(FULL_SENSOR_SET):
        raise RuntimeError(
            "The dataset does not contain every configured critical sensor."
        )

    scaler = joblib.load(scaler_path)
    data = {}

    for split in ("train", "validation", "test"):
        X, y, src, ts, _ = bench.build_windows(
            splits[split],
            features,
            scaler,
            root,
            window=bench.WINDOW,
            stride=bench.STRIDE,
            horizon=bench.FORECAST_HORIZON,
            max_per_file=bench.MAX_WINDOWS_PER_FILE,
        )

        cap = (
            bench.TRAIN_CAP_PER_CLASS
            if split == "train"
            else bench.VAL_TEST_CAP_PER_CLASS
        )

        X, y, src, ts = bench.cap_per_class(
            X,
            y,
            src,
            ts,
            cap,
            SEED + {"train": 1, "validation": 2, "test": 3}[split],
        )

        X = scaler.transform(
            X.reshape(-1, len(features))
        ).reshape(X.shape).astype(np.float32)

        data[split] = (X, y, src, ts)
        print(
            f"{split}: windows={len(y):,}; "
            f"classes={sorted(set(map(int, y)))}",
            flush=True,
        )

    classes = sorted(set(map(int, data["train"][1])))
    if 0 not in classes or len(classes) < 2:
        raise RuntimeError(f"Unexpected training labels: {classes}")

    Xtr, ytr_raw, _, _ = data["train"]
    Xva0, yva0, _, _ = data["validation"]
    Xte0, yte0, srct0, tst0 = data["test"]

    ytr, keep_tr = bench.encode_supported(ytr_raw, classes)
    Xtr = Xtr[keep_tr]

    yva, keep_va = bench.encode_supported(yva0, classes)
    Xva, yva_raw = Xva0[keep_va], yva0[keep_va]

    yte, keep_te = bench.encode_supported(yte0, classes)
    Xte, yte_raw = Xte0[keep_te], yte0[keep_te]
    srct, tst = srct0[keep_te], tst0[keep_te]

    counts = np.bincount(ytr, minlength=len(classes)).astype(float)
    class_weights = {
        i: len(ytr) / (len(classes) * max(counts[i], 1.0))
        for i in range(len(classes))
    }

    tf.keras.backend.clear_session()
    model = build_model((bench.WINDOW, len(features)), len(classes))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=2,
            factor=0.5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        Xtr,
        ytr,
        validation_data=(Xva, yva),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )

    model_path = MODEL_DIR / ARTIFACT_NAME
    model.save(model_path)

    pd.DataFrame(history.history).to_csv(
        OUTPUT_DIR / f"training_history_{MODEL_NAME}_full.csv",
        index=False,
    )

    pv = model.predict(Xva, batch_size=BATCH_SIZE, verbose=0)
    pt = model.predict(Xte, batch_size=BATCH_SIZE, verbose=0)

    val_metrics = bench.metrics_from_probs(
        yva_raw, np.asarray(pv), classes
    )
    test_metrics = bench.metrics_from_probs(
        yte_raw, np.asarray(pt), classes
    )

    risk_threshold, val_event_f1 = bench.binary_event_threshold(
        yva_raw, np.asarray(pv), classes
    )

    row = {
        "model": MODEL_NAME,
        "sensor_set": "critical-20",
        "feature_count": len(features),
        "artifact": ARTIFACT_NAME,
        "risk_threshold_from_validation": risk_threshold,
        "validation_event_f1_at_threshold": val_event_f1,
        **{f"val_{k}": v for k, v in val_metrics.items()},
        **{f"test_{k}": v for k, v in test_metrics.items()},
    }

    pd.DataFrame([row]).to_csv(
        OUTPUT_DIR / "modern_tcn_candidate_metrics.csv",
        index=False,
    )

    bench.write_classification_artifacts(
        f"{MODEL_NAME}_full_test", yte_raw, np.asarray(pt), classes
    )

    # Append results to existing comparison files without duplicate rows.
    for path in (
        OUTPUT_DIR / "benchmark_metrics.csv",
        OUTPUT_DIR / "model_metrics.csv",
    ):
        previous = pd.read_csv(path) if path.exists() else pd.DataFrame()

        if not previous.empty and "model" in previous.columns:
            previous = previous[
                ~(
                    (previous["model"] == MODEL_NAME)
                    & (previous["sensor_set"] == "critical-20")
                )
            ]

        combined = pd.concat(
            [previous, pd.DataFrame([row])],
            ignore_index=True,
            sort=False,
        )

        if {"val_macro_f1", "val_accuracy"}.issubset(combined.columns):
            combined = combined.sort_values(
                ["val_macro_f1", "val_accuracy"],
                ascending=False,
                na_position="last",
            )

        combined.to_csv(path, index=False)

    old_f1 = float(
        registry.get("selected_validation_macro_f1", -1)
    )
    old_acc = float(
        registry.get("selected_validation_accuracy", -1)
    )

    wins = (
        val_metrics["macro_f1"] > old_f1
        or (
            np.isclose(val_metrics["macro_f1"], old_f1)
            and val_metrics["accuracy"] > old_acc
        )
    )

    summary = {
        "model": MODEL_NAME,
        "architecture_note": (
            "Custom ModernTCN-inspired Keras adaptation, not the official "
            "ModernTCN implementation."
        ),
        "features": features,
        "class_labels": classes,
        "window": bench.WINDOW,
        "stride": bench.STRIDE,
        "forecast_horizon_observations": bench.FORECAST_HORIZON,
        "risk_threshold_from_validation": risk_threshold,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "beats_previous_selected_validation_score": bool(wins),
        "deployed_model_changed": False,
        "artifact": str(model_path),
    }

    (OUTPUT_DIR / "modern_tcn_candidate_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n===== MODERNTCN-INSPIRED CANDIDATE =====")
    print(json.dumps(summary, indent=2))
    print(
        "\nDeployment model was NOT changed. Review the benchmark "
        "before promoting any candidate."
    )

    del model, Xtr, Xva, Xte, pv, pt
    gc.collect()
    tf.keras.backend.clear_session()


if __name__ == "__main__":
    main()
