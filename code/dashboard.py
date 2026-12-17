"""Title-specific live-style well digital twin dashboard.

This is a research demonstrator. Sensor values come from normal 3W replay plus
explicit scenario perturbations, not live industrial hardware.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from digital_twin_core import (
    CONFIG_DIR,
    EVENT_NAMES,
    OUTPUT_DIR,
    ROOT,
    SENSOR_UNITS,
    get_event_name,
    load_bundle,
    load_sensor_reference,
    predict_window,
    recommend_for_class,
    robust_sensor_deviation,
    sensor_occlusion_sensitivity,
    shap_sensor_explanation,
)
from sensor_simulator import SCENARIOS, SensorSimulator

st.set_page_config(
    page_title="Well Asset Digital Twin | Predictive Maintenance",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Quiet, engineering-oriented visual system.
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.25rem; padding-bottom: 2rem; max-width: 1600px;}
    .hero {padding: 1.15rem 1.35rem; border: 1px solid rgba(130,145,165,.25); border-radius: 14px;
           background: linear-gradient(120deg, rgba(25,45,65,.07), rgba(60,110,120,.04)); margin-bottom: 1rem;}
    .eyebrow {text-transform: uppercase; letter-spacing: .11em; font-size: .72rem; font-weight: 700; opacity: .68;}
    .hero h1 {margin: .28rem 0 .35rem 0; font-size: 1.85rem;}
    .hero p {margin: 0; opacity: .78;}
    .subtle {opacity: .7; font-size: .88rem;}
    .mini-title {font-size: 1rem; font-weight: 700; margin-bottom: .3rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def load_asset_registry():
    path = CONFIG_DIR / "asset_registry.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "project_title": "Multimodal AI Framework for Predictive Maintenance of Critical Assets in the Oil & Gas Industry",
        "primary_asset_type": "Offshore oil production well / wellhead production system",
        "asset_id": "WELL-001-DEMO",
        "components": [],
        "sensor_registry": {},
    }


REGISTRY = load_asset_registry()
st.markdown(
    f"""
    <div class="hero">
      <div class="eyebrow">Research demonstrator · Oil &amp; gas · Condition monitoring</div>
      <h1>Well Asset Digital Twin</h1>
      <p>{REGISTRY.get('primary_asset_type', 'Oil production well')} · Temporal event prediction, sensor evidence and maintenance decision support</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption(
    "Scope note: the 3W dataset is oil-well process telemetry. The demo does not claim to monitor pump shafts, "
    "rotors or vibration because those channels are not supplied by this dataset."
)

# Model artifacts are trained locally from the official 3W dataset; data are not bundled.
try:
    bundle = load_bundle()
    sensor_reference = load_sensor_reference()
    simulator_missing = not (OUTPUT_DIR / "normal_reference.csv").exists()
    if simulator_missing:
        raise FileNotFoundError("outputs/normal_reference.csv was not produced; run the training/benchmark pipeline first.")
except Exception as exc:
    st.error("The research model is not ready to serve predictions yet.")
    st.warning(str(exc))
    st.markdown("**Run from the project root after placing 3W Parquet instances in `data/3W/dataset/files`:**")
    st.code(".\\.venv\\Scripts\\python.exe .\\src\\train_and_benchmark.py", language="powershell")
    st.markdown("### Configured asset and sensor map")
    st.write(f"**Primary asset:** {REGISTRY.get('primary_asset_type', 'Not configured')}")
    st.write(REGISTRY.get("asset_note", ""))
    components = REGISTRY.get("components", [])
    if components:
        st.dataframe(pd.DataFrame(components), use_container_width=True, hide_index=True)
    tags = REGISTRY.get("sensor_registry", {})
    if tags:
        tag_df = pd.DataFrame([{"Sensor tag": k, **v} for k, v in tags.items()])
        st.dataframe(tag_df, use_container_width=True, hide_index=True)
    st.info("No simulated predictions or fabricated accuracy figures are shown before model training is complete.")
    st.stop()


@st.cache_resource
def get_shared_simulator(feature_columns):
    # Constructed with a fixed seed but returned once per app process. A per-user
    # simulator is created below so one user's stream cannot advance another's.
    return SensorSimulator(feature_columns, seed=2026)


@st.cache_data
def get_registry_tables():
    return pd.DataFrame(REGISTRY.get("components", [])), pd.DataFrame(
        [{"Sensor tag": k, **v} for k, v in REGISTRY.get("sensor_registry", {}).items()]
    )


# Per-session simulation engine/state.
if "simulator" not in st.session_state:
    st.session_state.simulator = SensorSimulator(bundle.feature_columns, seed=int(np.random.randint(1, 1_000_000)))
if "sensor_history" not in st.session_state:
    st.session_state.sensor_history = []
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
if "alert_history" not in st.session_state:
    st.session_state.alert_history = []
if "streaming" not in st.session_state:
    st.session_state.streaming = False
if "active_scenario" not in st.session_state:
    st.session_state.active_scenario = "normal"
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
if "alert_active" not in st.session_state:
    st.session_state.alert_active = False
if "sensor_sensitivity" not in st.session_state:
    st.session_state.sensor_sensitivity = None
if "sensitivity_at" not in st.session_state:
    st.session_state.sensitivity_at = None
if "shap_explanation" not in st.session_state:
    st.session_state.shap_explanation = None
if "shap_explanation_at" not in st.session_state:
    st.session_state.shap_explanation_at = None


def reset_window(scenario: str):
    rows = st.session_state.simulator.start(scenario, window_length=bundle.window)
    now = datetime.now().astimezone()
    st.session_state.sensor_history = []
    for i, (_, row) in enumerate(rows.iterrows()):
        item = {c: float(row[c]) for c in bundle.feature_columns}
        item["timestamp"] = now - timedelta(seconds=bundle.window - i - 1)
        item["scenario"] = scenario
        st.session_state.sensor_history.append(item)
    st.session_state.prediction_history = []
    st.session_state.alert_history = []
    st.session_state.alert_active = False
    st.session_state.sensor_sensitivity = None
    st.session_state.sensitivity_at = None
    st.session_state.shap_explanation = None
    st.session_state.shap_explanation_at = None
    current = pd.DataFrame(st.session_state.sensor_history).loc[:, bundle.feature_columns].tail(bundle.window)
    st.session_state.last_prediction = predict_window(bundle, current)
    st.session_state.last_prediction["timestamp"] = now
    st.session_state.prediction_history.append({
        "timestamp": now,
        "event_risk": st.session_state.last_prediction["event_risk"],
        "predicted_event": st.session_state.last_prediction["predicted_event"],
        "predicted_class": st.session_state.last_prediction["predicted_class"],
        "risk_level": st.session_state.last_prediction["risk_level"],
    })


# Sidebar: asset identity, simulator and model details.
st.sidebar.header("Asset controls")
st.sidebar.text_input("Asset ID (demo)", value=REGISTRY.get("asset_id", "WELL-001-DEMO"), disabled=True)
st.sidebar.caption("Identity is a demonstrator placeholder—not a claim that this is a physical instrumented well.")
scenario_labels = list(SCENARIOS.keys())
scenario_label = st.sidebar.selectbox("Scenario", scenario_labels, index=0)
scenario_code = SCENARIOS[scenario_label]
if scenario_code != st.session_state.active_scenario:
    st.session_state.active_scenario = scenario_code
    reset_window(scenario_code)

start_col, pause_col = st.sidebar.columns(2)
if start_col.button("▶ Start", use_container_width=True, disabled=st.session_state.streaming):
    reset_window(st.session_state.active_scenario)
    st.session_state.streaming = True
if pause_col.button("Ⅱ Pause", use_container_width=True, disabled=not st.session_state.streaming):
    st.session_state.streaming = False
if st.sidebar.button("Reset scenario window", use_container_width=True):
    reset_window(st.session_state.active_scenario)

st.sidebar.divider()
st.sidebar.markdown("**Model selected by validation**")
st.sidebar.write(bundle.model_type.replace("_", " ").title())
st.sidebar.write(f"Feature set: **{bundle.feature_set}** ({len(bundle.feature_columns)} sensors)")
st.sidebar.write(f"Input window: **{bundle.window} observations**")
st.sidebar.write(f"Forecast horizon: **+{bundle.horizon} observations**")
st.sidebar.write(f"Event-risk threshold: **{bundle.risk_threshold:.2f}**")
st.sidebar.caption("Threshold is calibrated on the validation split and is not a safety-rated plant alarm limit.")

if not st.session_state.sensor_history:
    reset_window(st.session_state.active_scenario)


def add_one_live_sample():
    reading = st.session_state.simulator.next_reading(st.session_state.active_scenario)
    now = datetime.now().astimezone()
    reading["timestamp"] = now
    reading["scenario"] = st.session_state.active_scenario
    st.session_state.sensor_history.append(reading)
    st.session_state.sensor_history = st.session_state.sensor_history[-500:]
    sensor_df = pd.DataFrame(st.session_state.sensor_history)
    raw_window = sensor_df.loc[:, bundle.feature_columns].tail(bundle.window)
    prediction = predict_window(bundle, raw_window)
    prediction["timestamp"] = now
    st.session_state.last_prediction = prediction
    st.session_state.prediction_history.append({
        "timestamp": now,
        "event_risk": prediction["event_risk"],
        "predicted_event": prediction["predicted_event"],
        "predicted_class": prediction["predicted_class"],
        "risk_level": prediction["risk_level"],
    })
    st.session_state.prediction_history = st.session_state.prediction_history[-500:]
    risks = [p["event_risk"] for p in st.session_state.prediction_history[-3:]]
    persistently_high = len(risks) == 3 and all(r >= bundle.risk_threshold for r in risks)
    
    if persistently_high and not st.session_state.alert_active:
        st.session_state.alert_history.insert(0, {
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "severity": prediction["risk_level"],
            "event": prediction["predicted_event"],
            "predicted_class": prediction["predicted_class"],
            "confidence": prediction["prediction_confidence"],
            "risk": prediction["event_risk"],
            "recommendation": prediction["maintenance_recommendation"],
            "evidence_sensors": prediction.get("evidence_sensors", []),
            "scenario": SCENARIOS.get(
                st.session_state.active_scenario, "Unknown scenario"
            ),
        })
        st.session_state.alert_history = st.session_state.alert_history[:100]
        st.session_state.alert_active = True

        st.session_state.alert_history = st.session_state.alert_history[:100]
        st.session_state.alert_active = True
    elif prediction["event_risk"] < bundle.risk_threshold * 0.65:
        st.session_state.alert_active = False


def plot_line_chart(frame: pd.DataFrame, cols: list[str], title: str, unit: str, scale: float = 1.0):
    fig = go.Figure()
    for tag in cols:
        fig.add_trace(go.Scatter(
            x=frame["timestamp"], y=frame[tag] / scale,
            mode="lines", name=tag,
            hovertemplate=f"%{{x}}<br>{tag}: %{{y:.5g}} {unit}<extra></extra>",
        ))
    fig.update_layout(
        title=title, height=310, margin=dict(l=8, r=8, t=48, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis_title=None, yaxis_title=unit,
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,.15)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,.15)")
    return fig


@st.fragment(run_every=1)
def render_live_panel():
    if st.session_state.streaming:
        add_one_live_sample()
    if not st.session_state.sensor_history or st.session_state.last_prediction is None:
        st.info("Start the simulator to generate a timestamped sensor stream.")
        return

    pred = st.session_state.last_prediction
    hist = pd.DataFrame(st.session_state.sensor_history).tail(300).copy()
    hist["timestamp"] = pd.to_datetime(hist["timestamp"])
    latest = hist.iloc[-1]
    scenario_text = SCENARIOS.get(st.session_state.active_scenario, "Unknown scenario")
    state_text = "STREAMING" if st.session_state.streaming else "PAUSED"
    st.markdown(f"**Feed:** `{state_text}` · **Scenario:** {scenario_text} · **Last update:** {pred['timestamp'].strftime('%H:%M:%S %Z')}")
    st.caption(f"The model forecasts the event class {bundle.horizon} observations after the input window. The stream starts from a training-split normal-reference segment and applies a demo perturbation; it is not live telemetry or field-validated fault detection.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Aggregate event risk", f"{pred['event_risk'] * 100:.1f}%", help="1 − predicted probability of normal-operation class.")
    c2.metric("Prototype health indicator", f"{pred['health_index']:.1f} / 100", help="Defined as 100 × (1 − aggregate event risk); not a validated RUL/physical-health measure.")
    c3.metric("Forecast event", pred["predicted_event"], f"confidence {pred['prediction_confidence'] * 100:.1f}% · +{bundle.horizon} obs")
    c4.metric("Risk status", pred["risk_level"], f"threshold {bundle.risk_threshold:.2f}")

    pressure_cols = [c for c in bundle.feature_columns if c.startswith("P-") or c in ("PT-P", "P-TPT")]
    temp_cols = [c for c in bundle.feature_columns if c.startswith("T-")]
    flow_cols = [c for c in bundle.feature_columns if c.startswith("Q")]
    choke_cols = [c for c in bundle.feature_columns if c.startswith("ABER-")]
    valve_cols = [c for c in bundle.feature_columns if c.startswith("ESTADO-")]
    left, right = st.columns(2)
    with left:
        if pressure_cols:
            st.plotly_chart(plot_line_chart(hist, pressure_cols, "Pressure signals", "MPa", scale=1_000_000.0), use_container_width=True, key="pressure_plot")
        else:
            st.info("No pressure channels in the selected model.")
        if flow_cols:
            st.plotly_chart(plot_line_chart(hist, flow_cols, "Flow-related signals", "m³/s"), use_container_width=True, key="flow_plot")
        if choke_cols:
            st.plotly_chart(plot_line_chart(hist, choke_cols, "Choke openings", "%"), use_container_width=True, key="choke_plot")
    with right:
        if temp_cols:
            st.plotly_chart(plot_line_chart(hist, temp_cols, "Temperature signals", "°C"), use_container_width=True, key="temperature_plot")
        if valve_cols:
            st.plotly_chart(plot_line_chart(hist, valve_cols, "Valve state signals", "state (0 / 0.5 / 1)"), use_container_width=True, key="valve_plot")
        risk_df = pd.DataFrame(st.session_state.prediction_history).tail(300)
        if not risk_df.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=risk_df["timestamp"], y=100 * risk_df["event_risk"], mode="lines", name="Event risk"))
            fig.add_hline(y=100 * bundle.risk_threshold, line_dash="dash", annotation_text="Validation threshold")
            fig.update_layout(title="Rolling event risk", height=310, margin=dict(l=8, r=8, t=48, b=8), yaxis_title="Risk (%)", xaxis_title=None)
            st.plotly_chart(fig, use_container_width=True, key="risk_plot")

    st.subheader("Why was this state raised?")
    current_row = hist.iloc[-1]
    deviation = robust_sensor_deviation(current_row, sensor_reference, bundle.feature_columns)
    d1, d2 = st.columns([1.05, 1.25])
    with d1:
        st.markdown("**Current sensor values vs normal reference**")
        st.dataframe(
            deviation[["sensor", "value", "unit", "normal_median", "robust_z"]].head(10).round(4),
            use_container_width=True, hide_index=True,
        )
        st.caption("Robust z values describe deviation from the training-only normal reference, not causal attribution.")
    with d2:
        st.markdown("**Highest predicted classes**")
        prob_rows = []
        for cid, probability in zip(pred["class_labels"], pred["probabilities"]):
            prob_rows.append({"Class": int(cid), "Event": get_event_name(cid), "Probability (%)": round(float(probability) * 100, 2)})
        prob_df = pd.DataFrame(prob_rows).sort_values("Probability (%)", ascending=False).head(6)
        st.dataframe(prob_df, use_container_width=True, hide_index=True)
        st.markdown("**Maintenance decision support**")
        st.write(pred["maintenance_recommendation"])

        evidence_tags = pred.get("evidence_sensors", [])
        if evidence_tags:
            st.caption(
                "Relevant available sensor tags: " + ", ".join(evidence_tags)
            )
        else:
            st.caption(
                "No mapped evidence sensors are available in this model configuration. "
                "Verify the event using other process telemetry."
            )
        st.caption("This is a rule-mapped inspection recommendation based on predicted event class. Confirm with process readings and site procedures before intervention.")

    with st.expander("Calculate model sensor sensitivity (single-feature occlusion)"):
        st.write("Each sensor channel is replaced by its training-standardized mean across this window. A positive risk change means the model's event risk fell when that sensor was occluded. This is local model sensitivity, not a causal explanation or SHAP value.")
        if st.button("Calculate sensitivity for latest window", key="calc_sensitivity"):
            raw_win = hist.loc[:, bundle.feature_columns].tail(bundle.window)
            with st.spinner("Running one occlusion test per input sensor..."):
                st.session_state.sensor_sensitivity = sensor_occlusion_sensitivity(bundle, raw_win)
                st.session_state.sensitivity_at = pred["timestamp"]
        if st.session_state.sensor_sensitivity is not None:
            st.caption(f"Sensitivity calculated at {st.session_state.sensitivity_at.strftime('%H:%M:%S %Z')}; it does not auto-update with each new reading.")
            st.dataframe(st.session_state.sensor_sensitivity.round(4), use_container_width=True, hide_index=True)

    with st.expander("SHAP explanation (Random Forest only)"):
        st.write(
            "SHAP estimates how the model's engineered window-summary features contribute to "
            "the current aggregate event-risk prediction. Contributions are grouped by sensor. "
            "This is model attribution, not causal evidence or confirmation of a physical fault."
        )
        if bundle.model_type != "random_forest":
            st.info("This SHAP panel is currently implemented for the selected Random Forest model only.")
        else:
            if st.button("Calculate SHAP for latest window", key="calc_shap"):
                raw_win = hist.loc[:, bundle.feature_columns].tail(bundle.window)
                with st.spinner("Calculating SHAP contributions for the latest window..."):
                    try:
                        st.session_state.shap_explanation = shap_sensor_explanation(bundle, raw_win)
                        st.session_state.shap_explanation_at = pred["timestamp"]
                    except ImportError:
                        st.session_state.shap_explanation = None
                        st.error(r"SHAP is not installed. Run: .venv\Scripts\python.exe -m pip install shap")
                    except Exception as exc:
                        st.session_state.shap_explanation = None
                        st.error(f"SHAP could not calculate an explanation: {exc}")
            if st.session_state.shap_explanation is not None:
                st.caption(
                    f"Calculated at {st.session_state.shap_explanation_at.strftime('%H:%M:%S %Z')}; "
                    "the explanation does not auto-update with each new reading."
                )
                shap_df = st.session_state.shap_explanation
                st.plotly_chart(
                    go.Figure(go.Bar(
                        x=shap_df["mean_abs_shap"], y=shap_df["sensor"],
                        orientation="h", hovertemplate="%{y}<br>Mean |SHAP|: %{x:.5g}<extra></extra>"
                    )).update_layout(
                        title="Sensors ranked by absolute SHAP contribution",
                        xaxis_title="Mean absolute SHAP value (window-summary features)",
                        yaxis_title=None, height=max(320, 24 * len(shap_df)),
                        margin=dict(l=8, r=8, t=48, b=8), yaxis={"autorange": "reversed"}
                    ), use_container_width=True, key="shap_sensor_plot"
                )
                st.dataframe(shap_df.round(6), use_container_width=True, hide_index=True)
                st.caption(
                    "Mean absolute SHAP is a magnitude ranking and does not show direction. "
                    "The feature-level table groups last, mean, standard deviation, minimum, "
                    "maximum and slope features by their source sensor."
                )

    with st.expander("Asset / component scope and sensor ownership"):
        components, sensor_tags = get_registry_tables()
        st.markdown("**Component map**")
        st.dataframe(components, use_container_width=True, hide_index=True)
        st.markdown("**Selected sensor registry**")
        if not sensor_tags.empty:
            st.dataframe(sensor_tags[sensor_tags["Sensor tag"].isin(bundle.feature_columns)], use_container_width=True, hide_index=True)

    if st.session_state.alert_history:
        st.subheader("Maintenance alerts")
        st.dataframe(pd.DataFrame(st.session_state.alert_history), use_container_width=True, hide_index=True)
    else:
        st.subheader("Maintenance alerts")
        st.info("No persistent risk alert has crossed the validation-derived threshold in three consecutive demo windows.")

render_live_panel()

with st.expander("Research benchmark and sensor ablation (offline test evidence)"):
    benchmark_path = OUTPUT_DIR / "benchmark_metrics.csv"
    if benchmark_path.exists():
        benchmark = pd.read_csv(benchmark_path)
        display_columns = [c for c in (
            "model", "sensor_set", "feature_count", "val_accuracy", "val_macro_f1",
            "test_accuracy", "test_balanced_accuracy", "test_macro_f1", "test_weighted_f1",
            "test_event_precision", "test_event_recall", "test_event_f1", "test_n_scored",
        ) if c in benchmark.columns]
        st.dataframe(benchmark[display_columns].round(4), use_container_width=True, hide_index=True)
        st.caption("Rows are from the offline benchmark. The selected model was chosen using validation macro-F1 (accuracy breaks ties); test metrics are held-out reporting only. Compare full and compact sensor-set rows for the ablation.")
    else:
        st.info("Benchmark file has not been generated. Run src/train_and_benchmark.py.")

st.divider()
st.subheader("Optional visual inspection evidence")
st.write("Upload an asset photo or thermal image for the operator to inspect alongside sensor evidence. This image is not fed to the predictive model and does not automatically confirm or reject a fault in this version.")
upload = st.file_uploader("Inspection image (not AI-fused)", type=["png", "jpg", "jpeg", "webp"], key="inspection_image")
if upload is not None:
    st.image(upload, caption="Operator-provided inspection evidence — not model input", use_container_width=True)
    st.caption("To claim multimodal sensor-image fusion, the next research step is a labelled image dataset linked to the same asset/event and an evaluated fusion model.")

st.divider()
st.caption("Research integrity: this prototype forecasts the 3W event class +15 observations after an input window, then maps the forecast to decision support. It does not estimate remaining useful life, does not guarantee an impending failure, is not connected to live field sensors, and its health indicator is not physically calibrated.")
