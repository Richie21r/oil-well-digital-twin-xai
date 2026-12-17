from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.environ.get("DIGITAL_TWIN_PROJECT_ROOT", APP_DIR.parent)).resolve()
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

app = FastAPI(title="Oil & Gas 3D Digital Twin API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

bundle = None
reference = None
core = None
load_error: str | None = None

def initialise() -> None:
    global bundle, reference, core, load_error
    try:
        import digital_twin_core as imported_core
        core = imported_core
        bundle = core.load_bundle(PROJECT_ROOT / "models")
        ref_path = PROJECT_ROOT / "outputs" / "normal_reference.csv"
        if not ref_path.exists():
            raise FileNotFoundError(f"Missing normal reference: {ref_path}")
        frame = pd.read_csv(ref_path)
        missing = [c for c in bundle.feature_columns if c not in frame.columns]
        if missing:
            raise ValueError("normal_reference.csv is missing required sensor columns: " + ", ".join(missing))
        reference = frame.loc[:, bundle.feature_columns].tail(bundle.window).copy()
        if len(reference) < bundle.window:
            raise ValueError(f"Reference has {len(reference)} rows; expected at least {bundle.window}.")
        load_error = None
    except Exception as exc:
        bundle = None
        reference = None
        load_error = f"{type(exc).__name__}: {exc}"

initialise()

class ScenarioRequest(BaseModel):
    scenario: str = "normal"
    # Optional scenario-seed value is deliberately not used for training.
    seed: int = 42

def current_window(scenario: str) -> pd.DataFrame:
    if bundle is None or reference is None:
        raise RuntimeError(load_error or "Model bundle not available")
    frame = reference.copy().reset_index(drop=True)
    # Explicit illustrative perturbations. Never write these values back to disk.
    # These are visual scenarios, not physically calibrated process simulations.
    if scenario == "choke_restriction":
        for col in ("ABER-CKP",):
            if col in frame:
                frame[col] = frame[col] * 0.75
        for col in ("P-MON-CKP", "P-JUS-CKP"):
            if col in frame:
                frame[col] = frame[col] * 1.04
    elif scenario == "flow_instability":
        for col in ("QGL", "QBS"):
            if col in frame:
                values = frame[col].to_numpy(dtype=float)
                scale = np.linspace(0.94, 1.06, len(values))
                frame[col] = values * scale
        for col in ("PT-P", "P-PDG"):
            if col in frame:
                values = frame[col].to_numpy(dtype=float)
                frame[col] = values * (1 + 0.015 * np.sin(np.linspace(0, 4*np.pi, len(values))))
    elif scenario == "dhsv_state_demo":
        if "ESTADO-DHSV" in frame:
            frame["ESTADO-DHSV"] = 0.0
    elif scenario == "sensor_dropout_demo":
        # Demonstrates why missing-channel handling requires care. It uses NaNs,
        # which are then processed by the existing inference function.
        if "T-TPT" in frame:
            frame["T-TPT"] = np.nan
    return frame

def json_safe_prediction(pred: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in pred.items():
        if isinstance(value, np.ndarray):
            out[key] = value.tolist()
        elif isinstance(value, (np.floating, np.integer)):
            out[key] = value.item()
        elif isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        elif isinstance(value, list):
            out[key] = [v.item() if isinstance(v, (np.floating, np.integer)) else v for v in value]
        else:
            out[key] = str(value)
    return out

@app.get("/api/status")
def status():
    return {
        "api": "ready",
        "model_status": "loaded" if bundle is not None else "unavailable",
        "project_root": str(PROJECT_ROOT),
        "model_type": getattr(bundle, "model_type", None),
        "feature_set": getattr(bundle, "feature_set", None),
        "sensor_count": len(bundle.feature_columns) if bundle else 0,
        "window": bundle.window if bundle else 60,
        "horizon": bundle.horizon if bundle else 15,
        "reference_status": "loaded" if reference is not None else "unavailable",
        "error": load_error,
        "note": "Scenario replay only; not connected to live industrial telemetry."
    }

@app.get("/api/sensors")
def sensors():
    if bundle is None or reference is None:
        raise HTTPException(status_code=503, detail=load_error or "Model unavailable")
    row = reference.iloc[-1]
    return {
        "sensors": [
            {"tag": c, "value": float(row[c]) if pd.notna(row[c]) else None,
             "unit": core.SENSOR_UNITS.get(c, "engineering unit")}
            for c in bundle.feature_columns
        ]
    }

@app.post("/api/predict")
def predict(request: ScenarioRequest):
    if bundle is None or reference is None:
        raise HTTPException(status_code=503, detail=load_error or "Model unavailable")
    allowed = {"normal", "choke_restriction", "flow_instability", "dhsv_state_demo", "sensor_dropout_demo"}
    if request.scenario not in allowed:
        raise HTTPException(status_code=400, detail=f"Unknown scenario. Choose from {sorted(allowed)}")
    try:
        window = current_window(request.scenario)
        result = core.predict_window(bundle, window)
        prediction = json_safe_prediction(result)
        latest = window.iloc[-1]
        sensor_values = []
        for col in bundle.feature_columns:
            value = latest[col]
            sensor_values.append({
                "tag": col,
                "value": float(value) if pd.notna(value) and np.isfinite(value) else None,
                "unit": core.SENSOR_UNITS.get(col, "engineering unit"),
            })
        # Local, model-specific explanation: measure the change in aggregate event
        # risk when one sensor channel is replaced with its training-standardized
        # baseline. This is sensitivity analysis, not causal attribution.
        explanation = []
        try:
            sens = core.sensor_occlusion_sensitivity(bundle, window)
            sensor_lookup = {item["tag"]: item for item in sensor_values}
            baseline_median = reference.median(numeric_only=True)
            baseline_iqr = reference.quantile(0.75, numeric_only=True) - reference.quantile(0.25, numeric_only=True)
            for item in sens.to_dict(orient="records"):
                tag = item.get("sensor")
                current = sensor_lookup.get(tag, {}).get("value")
                base_med = float(baseline_median.get(tag, 0.0))
                scale = float(baseline_iqr.get(tag, 0.0))
                # IQR-scaled deviation avoids pretending engineering units are comparable.
                deviation = None
                if current is not None and np.isfinite(current):
                    deviation = float((current - base_med) / (scale if abs(scale) > 1e-12 else 1.0))
                delta = float(item.get("risk_delta_when_occluded", 0.0))
                if delta > 0.01:
                    direction = "Input raises model risk"
                elif delta < -0.01:
                    direction = "Input lowers model risk"
                else:
                    direction = "Small single-channel effect"
                explanation.append({
                    **item,
                    "current_value": current,
                    "unit": sensor_lookup.get(tag, {}).get("unit", "engineering unit"),
                    "baseline_median": base_med,
                    "deviation_iqr": deviation,
                    "direction": direction,
                    "risk_delta_percentage_points": delta * 100.0,
                })
            explanation.sort(key=lambda x: abs(float(x.get("risk_delta_when_occluded", 0.0))), reverse=True)
        except Exception as exc:
            explanation = [{"note": f"Sensor explainability unavailable: {type(exc).__name__}: {exc}"}]

        # Keep a separate shortlist of channels whose presence increases the
        # model's event risk in this specific replay window.
        risk_drivers = [x for x in explanation if x.get("sensor") and float(x.get("risk_delta_when_occluded", 0.0)) > 0.01]
        risk_drivers.sort(key=lambda x: float(x.get("risk_delta_when_occluded", 0.0)), reverse=True)
        return {
            "scenario": request.scenario,
            "simulated": request.scenario != "normal",
            "prediction": prediction,
            "sensors": sensor_values,
            "occlusion_sensitivity": explanation,
            "risk_drivers": risk_drivers[:5],
            "evidence_sensors": prediction.get("evidence_sensors", []),
            "maintenance_recommendation": prediction.get("maintenance_recommendation", "Review the event prediction with an operator."),
            "explainability_method": "Single-sensor occlusion sensitivity: each channel is replaced by its standardized baseline and the change in aggregate event risk is measured. This indicates model sensitivity, not causation.",
            "disclaimer": "Scenario replay research prototype. Predictions are decision support, not safety-rated alarms or autonomous work orders."
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {type(exc).__name__}: {exc}")
