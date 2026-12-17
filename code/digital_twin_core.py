"""Shared schema, preprocessing, model loading, prediction and decision logic.

This module intentionally keeps the target label (`class`) and operational
state label (`state`) out of model features. All fitted preprocessing must be
learned from training instances only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd

MAX_ABS_SENSOR_VALUE = 1e12

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "3W" / "dataset" / "files"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
CONFIG_DIR = ROOT / "config"

WINDOW = 60
STRIDE = 15
FORECAST_HORIZON = 15  # predict class 15 observations after the last input row
SEED = 42

# Engineering-motivated shortlist. These are candidate signals, not a claim
# that every one is indispensable. train_and_benchmark.py runs a sensor-set
# ablation between this shortlist and the compact core set below.
FULL_SENSOR_SET = [
    "ABER-CKP",       # production choke opening [%]
    "P-MON-CKP",      # upstream production choke pressure [Pa]
    "P-JUS-CKP",      # downstream production choke pressure [Pa]
    "PT-P",           # production-line pressure [Pa]
    "P-PDG",          # permanent downhole gauge pressure [Pa]
    "P-TPT",          # subsea TPT pressure [Pa]
    "P-ANULAR",       # well annulus pressure [Pa]
    "ABER-CKGL",      # gas-lift choke opening [%]
    "P-MON-CKGL",     # upstream gas-lift choke pressure [Pa]
    "P-JUS-CKGL",     # downstream gas-lift choke pressure [Pa]
    "QGL",            # gas-lift flow [m^3/s]
    "QBS",            # service-pump flow [m^3/s]
    "P-JUS-BS",       # downstream service-pump pressure [Pa]
    "T-MON-CKP",      # upstream production choke temperature [deg C]
    "T-JUS-CKP",      # downstream production choke temperature [deg C]
    "T-PDG",          # downhole temperature [deg C]
    "T-TPT",          # subsea TPT temperature [deg C]
    "ESTADO-DHSV",    # downhole safety valve state
    "ESTADO-SDV-P",   # production shutdown valve state
    "ESTADO-W1",      # production wing valve state
]

# Compact candidate subset used for the sensor ablation. It deliberately keeps
# one or more channels for production choke, pressure, gas-lift, temperature,
# and the safety valve. Results—not intuition—must decide if it is adequate.
CORE_SENSOR_SET = [
    "ABER-CKP",
    "P-MON-CKP",
    "P-JUS-CKP",
    "PT-P",
    "P-PDG",
    "P-TPT",
    "ABER-CKGL",
    "P-MON-CKGL",
    "QGL",
    "T-PDG",
    "T-TPT",
    "ESTADO-DHSV",
]

SENSOR_UNITS = {
    "ABER-CKGL": "%", "ABER-CKP": "%",
    "ESTADO-DHSV": "state (0/0.5/1)", "ESTADO-M1": "state (0/0.5/1)",
    "ESTADO-M2": "state (0/0.5/1)", "ESTADO-PXO": "state (0/0.5/1)",
    "ESTADO-SDV-GL": "state (0/0.5/1)", "ESTADO-SDV-P": "state (0/0.5/1)",
    "ESTADO-W1": "state (0/0.5/1)", "ESTADO-W2": "state (0/0.5/1)",
    "ESTADO-XO": "state (0/0.5/1)",
    "P-ANULAR": "Pa", "P-JUS-BS": "Pa", "P-JUS-CKGL": "Pa",
    "P-JUS-CKP": "Pa", "P-MON-CKGL": "Pa", "P-MON-CKP": "Pa",
    "P-MON-SDV-P": "Pa", "P-PDG": "Pa", "PT-P": "Pa", "P-TPT": "Pa",
    "QBS": "m³/s", "QGL": "m³/s",
    "T-JUS-CKP": "°C", "T-MON-CKP": "°C", "T-PDG": "°C", "T-TPT": "°C",
}

EVENT_NAMES = {
    0: "Normal operation",
    1: "Abrupt increase of BSW",
    2: "Spurious closure of DHSV",
    3: "Severe slugging",
    4: "Flow instability",
    5: "Rapid productivity loss",
    6: "Quick restriction in PCK",
    7: "Scaling in PCK",
    8: "Hydrate in production line",
    9: "Hydrate in service line",
}
TRANSIENT_CODES = {101, 102, 105, 106, 107, 108, 109}

EVENT_RECOMMENDATIONS = {
    0: {
        "action": "Continue routine condition monitoring. Do not schedule intervention from this prediction alone.",
        "evidence": ["maintain pressure, flow, temperature and valve-state trends"],
    },
    1: {
        "action": "Verify the BSW / water-cut measurement and corroborate the production change with operating records before intervention.",
        "evidence": ["PT-P", "P-PDG", "P-TPT", "ABER-CKP"],
    },
    2: {
        "action": "Verify DHSV state, control/actuation records and related pressure response; escalate according to site safety procedures if confirmed.",
        "evidence": ["ESTADO-DHSV", "P-PDG", "PT-P", "P-TPT"],
    },
    3: {
        "action": "Review oscillation patterns in pressure and available flow channels; verify operating conditions before changing set points.",
        "evidence": ["PT-P", "P-PDG", "P-TPT", "QGL"],
    },
    4: {
        "action": "Inspect recent pressure/flow variability and confirm the operating regime. Check sensor quality before treating it as a process event.",
        "evidence": ["P-MON-CKP", "P-JUS-CKP", "PT-P", "QGL"],
    },
    5: {
        "action": "Compare the production-choke position and pressure/temperature trends with the recent baseline; review the productivity-loss indication with an operator.",
        "evidence": ["ABER-CKP", "P-MON-CKP", "P-JUS-CKP", "PT-P", "P-PDG"],
    },
    6: {
        "action": "Verify production-choke position and upstream/downstream pressure behaviour; inspect the choke only after confirming the indication.",
        "evidence": ["ABER-CKP", "P-MON-CKP", "P-JUS-CKP", "T-MON-CKP", "T-JUS-CKP"],
    },
    7: {
        "action": "Review production-choke differential-pressure and temperature trends and arrange a scale-related inspection/verification if corroborated.",
        "evidence": ["ABER-CKP", "P-MON-CKP", "P-JUS-CKP", "T-MON-CKP", "T-JUS-CKP"],
    },
    8: {
        "action": "Verify production-line pressure, temperature and flow-related evidence; follow the site's approved hydrate-management procedure if confirmed.",
        "evidence": ["PT-P", "P-TPT", "T-TPT", "P-MON-CKP", "P-JUS-CKP"],
    },
    9: {
        "action": "Verify service-pump pressure and flow readings and operating records; follow the site's approved service-line response if confirmed.",
        "evidence": ["P-JUS-BS", "QBS"],
    },
}


def ensure_project_dirs() -> None:
    for path in (OUTPUT_DIR, MODEL_DIR, CONFIG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def read_instance(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        # The official 3W Parquet instances store observation timestamps in the
        # index; make chronological ordering explicit before windowing.
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.sort_index(kind="stable")
        return df
    if path.suffix.lower() == ".csv":
        # Do not assume the first CSV column is an index: it could be a sensor.
        # If an explicit timestamp column exists, sort by it without using it as X.
        df = pd.read_csv(path)
        for time_col in ("timestamp", "datetime", "event_time", "time"):
            if time_col in df.columns:
                parsed = pd.to_datetime(df[time_col], errors="coerce")
                if parsed.notna().sum() >= 0.9 * len(df):
                    df = df.assign(_sort_timestamp=parsed).sort_values("_sort_timestamp", kind="stable").drop(columns="_sort_timestamp")
                    break
        return df
    raise ValueError(f"Unsupported data file format: {path}")


def list_instances(data_root: str | Path = DATA_ROOT) -> list[Path]:
    root = Path(data_root)
    return sorted(root.rglob("*.parquet")) + sorted(root.rglob("*.csv"))


def available_sensor_columns(df: pd.DataFrame, requested: Iterable[str]) -> list[str]:
    """Return requested features in fixed registry order; fail on missing tags."""
    missing = [c for c in requested if c not in df.columns]
    if missing:
        raise ValueError(
            "Input instance is missing configured sensor columns: " + ", ".join(missing)
        )
    return list(requested)


def clean_sensor_frame(
    df: pd.DataFrame,
    features: Iterable[str],
    fallback_medians: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Clean selected sensor columns and guarantee finite float64 output."""

    columns = list(features)
    available_sensor_columns(df, columns)

    # Convert invalid strings and non-numeric values to NaN.
    x = df.loc[:, columns].copy()

    for col in columns:
        x[col] = pd.to_numeric(x[col], errors="coerce")

    # Remove infinities before performing any further calculations.
    x = x.replace([np.inf, -np.inf], np.nan)

    # Remove extreme numerical corruption.
    # This is a data-quality guard, not an engineering alarm threshold.
    x = x.mask(x.abs() > MAX_ABS_SENSOR_VALUE, np.nan)

    # Fill gaps within each sensor's time series.
    x = x.interpolate(
        method="linear",
        limit_direction="both",
        axis=0,
    )

    # Fill remaining gaps using medians from this cleaned instance.
    medians = x.median(numeric_only=True)
    x = x.fillna(medians)

    # Use supplied fallbacks only when instance data cannot fill a gap.
    if fallback_medians:
        safe_fallbacks = {}

        for col in columns:
            value = fallback_medians.get(col, 0.0)

            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError):
                value = 0.0

            if not np.isfinite(value) or abs(value) > MAX_ABS_SENSOR_VALUE:
                value = 0.0

            safe_fallbacks[col] = value

        x = x.fillna(safe_fallbacks)

    # Last-resort fill and clipping.
    x = x.fillna(0.0)
    x = x.clip(
        lower=-MAX_ABS_SENSOR_VALUE,
        upper=MAX_ABS_SENSOR_VALUE,
    )

    # IMPORTANT: keep float64 here to avoid overflow during conversion.
    values = x.to_numpy(dtype=np.float64, copy=True)

    if not np.isfinite(values).all():
        raise ValueError(
            "Sensor cleaning failed: NaN or infinity remains. "
            "Inspect the source data and sensor columns."
        )

    return pd.DataFrame(
        values,
        columns=columns,
        index=df.index,
    )


def get_event_name(class_id: int | float | str) -> str:
    try:
        cid = int(class_id)
    except (ValueError, TypeError):
        return "Unknown / unavailable label"
    transient = cid in TRANSIENT_CODES
    base = cid - 100 if transient else cid
    name = EVENT_NAMES.get(base, f"Unmapped class {cid}")
    return f"Transient: {name}" if transient else name


def get_event_base_class(class_id: int | float | str) -> int:
    cid = int(class_id)
    return cid - 100 if cid in TRANSIENT_CODES else cid



def recommend_for_class(
    class_id: int | float | str,
    confidence: float | None = None,
    available_sensors: Iterable[str] | None = None,
) -> dict[str, Any]:
    """
    Return event-specific maintenance decision support.

    Confidence is the model's highest class probability; it is not
    automatically a calibrated probability of a physical equipment fault.

    Evidence tags are filtered to the sensors available to the selected model.
    Recommendations are inspection guidance, not autonomous work orders.
    """
    try:
        cid = int(class_id)
    except (ValueError, TypeError, OverflowError):
        return {
            "action": (
                "Prediction label is unavailable. Verify sensor inputs and "
                "review the process trends manually."
            ),
            "evidence": [],
            "expected_evidence": [],
            "confidence_note": "Prediction unavailable",
        }

    base = get_event_base_class(cid)
    template = EVENT_RECOMMENDATIONS.get(
        base,
        {
            "action": (
                "Review the predicted event and corresponding sensor trends "
                "with an operator before considering intervention."
            ),
            "evidence": [],
        },
    )

    action = str(template["action"])
    expected_evidence = list(template.get("evidence", []))

    if available_sensors is None:
        evidence = expected_evidence.copy()
    else:
        available = set(available_sensors)

        # For a normal prediction, the existing evidence entry is guidance,
        # not a physical sensor tag. Return relevant available sensor tags.
        if base == 0:
            evidence = [
                tag for tag in available_sensors
                if (
                    tag.startswith(("P-", "PT-", "Q", "T-", "ABER-", "ESTADO-"))
                )
            ][:8]
        else:
            evidence = [
                tag for tag in expected_evidence
                if tag in available
            ]

            missing_evidence = [
                tag for tag in expected_evidence
                if tag not in available
            ]

            if missing_evidence:
                action += (
                    " Some usual corroborating channels are not included "
                    "in this model's selected sensor set; verify them using "
                    "available plant telemetry or operator records."
                )

    # Explicitly map transient classes to the corresponding event family.
    if cid in TRANSIENT_CODES:
        action = (
            "The model predicts a transient phase associated with this event. "
            "Review consecutive windows to confirm event progression. "
            + action
        )

    # Confidence-aware wording. These are display bands, not validated
    # probabilities or safety thresholds.
    confidence_note = "Confidence unavailable"

    if confidence is not None:
        try:
            confidence = float(confidence)
        except (TypeError, ValueError, OverflowError):
            confidence = float("nan")

        if not np.isfinite(confidence):
            confidence_note = "Confidence unavailable"
        elif confidence < 0.40:
            confidence_note = "Low model confidence"
            action = (
                "LOW CONFIDENCE: treat this as a screening signal only. "
                "Verify the sensor readings and event evidence, and review "
                "consecutive predictions before selecting an intervention. "
                + action
            )
        elif confidence < 0.65:
            confidence_note = "Moderate model confidence"
            action = (
                "MODERATE CONFIDENCE: corroborate the predicted event using "
                "the listed sensor evidence and consecutive windows before "
                "selecting an intervention. "
                + action
            )
        else:
            confidence_note = "Top-class probability ≥ 65%; calibration unverified"
            action = (
                "Verify this model prediction against the listed sensor "
                "evidence and operating records. Model confidence alone does "
                "not confirm a physical fault. "
                + action
            )

    return {
        "action": action,
        "evidence": evidence,
        "expected_evidence": expected_evidence,
        "confidence_note": confidence_note,
    }



def risk_level_from_score(risk: float, threshold: float) -> str:
    """Prototype status thresholds; not safety-rated alarm limits."""
    risk = float(np.clip(risk, 0.0, 1.0))
    threshold = float(np.clip(threshold, 0.01, 0.99))
    if risk < threshold * 0.65:
        return "LOW"
    if risk < threshold:
        return "WATCH"
    critical_cutoff = min(0.98, max(threshold + 0.25, 0.85))
    if risk < critical_cutoff:
        return "HIGH"
    return "CRITICAL"


@dataclass
class ModelBundle:
    model: Any
    scaler: Any
    model_type: str
    artifact_path: Path
    feature_columns: list[str]
    class_labels: list[int]
    window: int
    stride: int
    horizon: int
    risk_threshold: float
    feature_set: str
    metadata: dict[str, Any]


def load_bundle(model_dir: str | Path = MODEL_DIR) -> ModelBundle:
    """Load the selected model and the exact matching feature/scaler metadata."""
    model_dir = Path(model_dir)
    registry_path = model_dir / "best_model.json"
    if not registry_path.exists():
        raise FileNotFoundError(
            f"No trained model registry found at {registry_path}. "
            "Run: python src/train_and_benchmark.py"
        )
    meta = json.loads(registry_path.read_text(encoding="utf-8"))
    artifact_path = model_dir / meta["artifact"]
    scaler_path = model_dir / meta["scaler"]
    if not artifact_path.exists() or not scaler_path.exists():
        raise FileNotFoundError(
            f"Best-model artifacts are incomplete. Expected {artifact_path} and {scaler_path}."
        )
    scaler = joblib.load(scaler_path)
    model_type = meta["model_type"]
    if model_type == "random_forest":
        model = joblib.load(artifact_path)
    else:
        import tensorflow as tf
        model = tf.keras.models.load_model(
            artifact_path,
            custom_objects={"PositionEmbedding": PositionEmbedding},
            compile=False,
        )
    return ModelBundle(
        model=model,
        scaler=scaler,
        model_type=model_type,
        artifact_path=artifact_path,
        feature_columns=list(meta["feature_columns"]),
        class_labels=[int(x) for x in meta["class_labels"]],
        window=int(meta["window"]),
        stride=int(meta.get("stride", STRIDE)),
        horizon=int(meta.get("forecast_horizon", FORECAST_HORIZON)),
        risk_threshold=float(meta.get("risk_threshold", 0.5)),
        feature_set=str(meta.get("feature_set", "full")),
        metadata=meta,
    )


def window_summary_features(x: np.ndarray) -> np.ndarray:
    """Feature-based baseline representation of a scaled [time, sensors] window."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x[None, ...]
    t = x.shape[1]
    slope = (x[:, -1, :] - x[:, 0, :]) / max(t - 1, 1)
    summary = [
        x[:, -1, :],
        np.mean(x, axis=1),
        np.std(x, axis=1),
        np.min(x, axis=1),
        np.max(x, axis=1),
        slope,
    ]
    return np.concatenate(summary, axis=1).astype(np.float32)


def _probabilities_for_scaled_sequence(bundle: ModelBundle, scaled_window: np.ndarray) -> np.ndarray:
    x = np.asarray(scaled_window, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected [time, sensors] window, got {x.shape}")
    if x.shape != (bundle.window, len(bundle.feature_columns)):
        raise ValueError(
            f"Window/model mismatch: expected {(bundle.window, len(bundle.feature_columns))}, got {x.shape}"
        )
    n_classes = len(bundle.class_labels)
    if bundle.model_type == "random_forest":
        pred = bundle.model.predict_proba(window_summary_features(x))[0]
        probs = np.zeros(n_classes, dtype=np.float64)
        for src_col, encoded_class in enumerate(bundle.model.classes_):
            i = int(encoded_class)
            if 0 <= i < n_classes:
                probs[i] = float(pred[src_col])
        return probs
    raw = bundle.model.predict(x[None, ...], verbose=0)[0]
    raw = np.asarray(raw, dtype=np.float64)
    raw = np.clip(raw, 0.0, None)
    total = raw.sum()
    if total <= 0:
        return np.full(n_classes, 1.0 / max(n_classes, 1))
    return raw / total


def predict_window(bundle: ModelBundle, raw_window: pd.DataFrame | np.ndarray) -> dict[str, Any]:
    """Predict one window in engineering units and return transparent twin indicators."""
    if isinstance(raw_window, pd.DataFrame):
        xdf = raw_window.loc[:, bundle.feature_columns]
    else:
        arr = np.asarray(raw_window, dtype=np.float32)
        xdf = pd.DataFrame(arr, columns=bundle.feature_columns)
    xdf = xdf.replace([np.inf, -np.inf], np.nan).interpolate(limit_direction="both")
    xdf = xdf.fillna(xdf.median()).fillna(0.0)
    raw = xdf.to_numpy(dtype=np.float32)
    scaled = bundle.scaler.transform(raw).astype(np.float32)
    probs = _probabilities_for_scaled_sequence(bundle, scaled)
    pred_idx = int(np.argmax(probs))
    pred_class = int(bundle.class_labels[pred_idx])
    normal_idx = next((i for i, c in enumerate(bundle.class_labels) if c == 0), None)
    event_risk = float(1.0 - probs[normal_idx]) if normal_idx is not None else 1.0
    event_risk = float(np.clip(event_risk, 0.0, 1.0))
    advice = recommend_for_class(
        pred_class,
        confidence=float(probs[pred_idx]),
        available_sensors=bundle.feature_columns,
    )
    # When aggregate event risk is raised but no non-normal class is the winner,
    # avoid pretending a specific fault was identified.
    if event_risk >= bundle.risk_threshold and pred_class == 0:
        advice = {
            "action": (
                "Aggregate event risk is elevated but normal operation remains the top class. "
                "Verify sensor quality and inspect the recent pressure, flow, temperature and valve trends; "
                "review consecutive windows before selecting an intervention."
            ),
            "evidence": list(bundle.feature_columns),
        }
    return {
        "predicted_class": pred_class,
        "predicted_event": get_event_name(pred_class),
        "prediction_confidence": float(probs[pred_idx]),
        "probabilities": probs,
        "class_labels": list(bundle.class_labels),
        "event_risk": event_risk,
        "health_index": float(np.clip(100.0 * (1.0 - event_risk), 0.0, 100.0)),
        "risk_level": risk_level_from_score(event_risk, bundle.risk_threshold),
        "risk_threshold": bundle.risk_threshold,
        "maintenance_recommendation": advice["action"],
        "evidence_sensors": advice["evidence"],
        "scaled_window": scaled,
    }


def robust_sensor_deviation(
    row: pd.Series | dict[str, float],
    reference: dict[str, Any],
    feature_columns: Iterable[str],
) -> pd.DataFrame:
    """Calculate robust sensor deviations from a training-only normal reference."""
    rows: list[dict[str, Any]] = []
    medians = reference.get("median", {})
    iqrs = reference.get("iqr", {})
    units = reference.get("units", SENSOR_UNITS)
    for col in feature_columns:
        value = float(row[col])
        med = float(medians.get(col, 0.0))
        iqr = float(iqrs.get(col, 0.0))
        scale = iqr / 1.349 if iqr > 1e-12 else max(abs(med) * 0.01, 1.0)
        z = (value - med) / scale
        rows.append({
            "sensor": col,
            "value": value,
            "normal_median": med,
            "robust_z": float(z),
            "absolute_deviation": float(abs(z)),
            "unit": units.get(col, "unknown"),
        })
    return pd.DataFrame(rows).sort_values("absolute_deviation", ascending=False).reset_index(drop=True)


def load_sensor_reference(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else OUTPUT_DIR / "sensor_reference.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Sensor reference profile is missing: {path}. Train/benchmark the system first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


# Defined lazily at import time only when TensorFlow is installed. Register the
# layer by its class name for safe loading of trained Transformer models.
try:
    import tensorflow as tf

    @tf.keras.utils.register_keras_serializable(package="OilGasDigitalTwin")
    class PositionEmbedding(tf.keras.layers.Layer):
        def build(self, input_shape):
            self.position_embedding = self.add_weight(
                name="position_embedding",
                shape=(int(input_shape[1]), int(input_shape[2])),
                initializer="glorot_uniform",
                trainable=True,
            )
            super().build(input_shape)

        def call(self, inputs):
            return inputs + self.position_embedding[None, :, :]

        def get_config(self):
            return super().get_config()
except Exception:  # Allows dataset diagnostics without TensorFlow import.
    class PositionEmbedding:  # type: ignore[no-redef]
        pass


def shap_sensor_explanation(bundle: ModelBundle, raw_window: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Explain aggregate event probability for a Random Forest and group SHAP by sensor.

    The forest consumes six window-summary features per sensor (last, mean, std,
    min, max, slope). SHAP values for all non-normal classes are summed to explain
    aggregate event probability, then absolute contributions are grouped by sensor.
    This is model attribution, not causal explanation.
    """
    if bundle.model_type != "random_forest":
        raise ValueError("SHAP sensor explanation currently supports Random Forest only.")
    try:
        import shap
    except ImportError as exc:
        raise ImportError("The optional 'shap' package is not installed.") from exc

    if isinstance(raw_window, pd.DataFrame):
        xdf = raw_window.loc[:, bundle.feature_columns]
    else:
        xdf = pd.DataFrame(np.asarray(raw_window, dtype=np.float32), columns=bundle.feature_columns)
    xdf = xdf.replace([np.inf, -np.inf], np.nan).interpolate(limit_direction="both")
    xdf = xdf.fillna(xdf.median()).fillna(0.0)
    scaled = bundle.scaler.transform(xdf.to_numpy(dtype=np.float32)).astype(np.float32)
    summary = window_summary_features(scaled)
    sensors = list(bundle.feature_columns)
    feature_names = [f"{stat}::{sensor}" for stat in ("last", "mean", "std", "min", "max", "slope") for sensor in sensors]

    explainer = shap.TreeExplainer(bundle.model)
    values = explainer.shap_values(summary)
    # SHAP versions differ: older releases return a list per class; newer ones
    # may return [samples, features, classes]. Handle both without assuming order.
    class_ids = [int(x) for x in getattr(bundle.model, "classes_", [])]
    nonnormal_indices = [i for i, encoded in enumerate(class_ids)
                         if 0 <= encoded < len(bundle.class_labels) and bundle.class_labels[encoded] != 0]
    if not nonnormal_indices:
        raise ValueError("Could not identify non-normal classes in the loaded Random Forest.")
    if isinstance(values, list):
        if max(nonnormal_indices) >= len(values):
            raise ValueError("SHAP output class dimensions do not match the model classes.")
        selected = np.stack([np.asarray(values[i]) for i in nonnormal_indices], axis=-1)
        grouped_class_values = selected.sum(axis=-1)
    else:
        arr = np.asarray(values)
        if arr.ndim == 3:
            if max(nonnormal_indices) >= arr.shape[-1]:
                raise ValueError("SHAP output class dimensions do not match the model classes.")
            grouped_class_values = arr[:, :, nonnormal_indices].sum(axis=-1)
        elif arr.ndim == 2:
            # Some SHAP/model combinations return a single output only.
            grouped_class_values = arr
        else:
            raise ValueError(f"Unexpected SHAP output shape: {arr.shape}")

    row_values = np.asarray(grouped_class_values)[0]
    if len(row_values) != len(feature_names):
        raise ValueError(f"Expected {len(feature_names)} SHAP feature values, received {len(row_values)}.")
    rows = []
    for i, sensor in enumerate(sensors):
        idx = [j for j, name in enumerate(feature_names) if name.endswith("::" + sensor)]
        contributions = row_values[idx]
        rows.append({
            "sensor": sensor,
            "mean_abs_shap": float(np.mean(np.abs(contributions))),
            "sum_abs_shap": float(np.sum(np.abs(contributions))),
            "net_shap_contribution": float(np.sum(contributions)),
        })
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def sensor_occlusion_sensitivity(bundle: ModelBundle, raw_window: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Single-sensor occlusion sensitivity, not causal/SHAP explanation.

    Each channel is set to its training-standardized mean (0) throughout the
    current window. A positive delta means predicted aggregate event risk fell
    when that channel was occluded, indicating model sensitivity to that input.
    """
    if isinstance(raw_window, pd.DataFrame):
        xdf = raw_window.loc[:, bundle.feature_columns]
    else:
        xdf = pd.DataFrame(np.asarray(raw_window, dtype=np.float32), columns=bundle.feature_columns)
    xdf = xdf.replace([np.inf, -np.inf], np.nan).interpolate(limit_direction="both")
    xdf = xdf.fillna(xdf.median()).fillna(0.0)
    scaled = bundle.scaler.transform(xdf.to_numpy(dtype=np.float32)).astype(np.float32)
    full_probs = _probabilities_for_scaled_sequence(bundle, scaled)
    normal_idx = next((i for i, c in enumerate(bundle.class_labels) if c == 0), None)
    full_risk = float(1.0 - full_probs[normal_idx]) if normal_idx is not None else 1.0
    rows = []
    for i, tag in enumerate(bundle.feature_columns):
        occluded = scaled.copy()
        occluded[:, i] = 0.0
        probs = _probabilities_for_scaled_sequence(bundle, occluded)
        risk = float(1.0 - probs[normal_idx]) if normal_idx is not None else 1.0
        rows.append({
            "sensor": tag,
            "risk_without_sensor": risk,
            "risk_delta_when_occluded": full_risk - risk,
            "interpretation": "Raises model risk in this window" if full_risk - risk > 0.01 else (
                "Lowers model risk in this window" if full_risk - risk < -0.01 else "Small single-channel effect"
            ),
        })
    return pd.DataFrame(rows).sort_values("risk_delta_when_occluded", ascending=False).reset_index(drop=True)
