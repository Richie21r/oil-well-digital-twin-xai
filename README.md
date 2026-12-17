# Adaptive Cognitive Digital Twin for Predictive Maintenance of Oil & Gas Assets

**An Explainable AI (XAI)-Driven Digital Twin Framework for Oil-Well Operational Event Forecasting and Predictive Maintenance.**

## Overview

This project presents an Adaptive Cognitive Digital Twin framework designed to forecast undesirable operational events in oil wells using multivariate sensor data.

The system integrates machine learning, explainable AI, and interactive 3D visualization to support operational monitoring and maintenance decision-making in the oil and gas industry.

Using the **Petrobras 3W Dataset 2.0.0**, the framework analyses historical oil-well sensor measurements, extracts temporal statistical features, and predicts future operational conditions using a Random Forest classifier.

The model outputs are integrated into a digital-twin-oriented monitoring application featuring operational risk indicators, sensor analysis, scenario replay, explainability, and maintenance recommendations.

## Key Features

- Multivariate oil-well sensor data processing.
- Temporal window construction and statistical feature engineering.
- Random Forest-based operational event forecasting.
- 17-class operational condition classification.
- Explainable AI through sensor-occlusion sensitivity analysis.
- Event-risk assessment and health-oriented indicators.
- Interactive 3D oil-well visualization.
- Sensor selection and monitoring.
- Scenario replay and operational condition analysis.
- Maintenance-oriented recommendations.
- Streamlit analytical dashboard.
- React and Three.js digital twin companion application.

## System Architecture

The framework consists of six major functional stages:

1. **Data Acquisition and Preprocessing**
   - Petrobras 3W Dataset 2.0.0.
   - Sensor data cleaning and missing-value handling.
   - Selection of 20 sensor variables.
   - Temporal window construction.

2. **Feature Engineering**
   - 60-observation input windows.
   - Six statistical features per sensor.
   - 120-dimensional feature representation.
   - File-level training, validation and test separation.

3. **Operational Event Forecasting**
   - Random Forest classification.
   - 17 operational classes.
   - Forecasting 15 observations beyond the input window.
   - Probability-based predictions.

4. **Model Evaluation**
   - Accuracy and balanced accuracy.
   - Macro and weighted F1-score.
   - Precision and recall.
   - Confusion matrix and classification report.

5. **Explainability and Digital Twin**
   - Sensor-occlusion sensitivity analysis.
   - Signed event-risk variation.
   - 3D wellhead representation.
   - Operational state and risk visualization.

6. **Decision Support**
   - Event-risk monitoring.
   - Health-oriented indicators.
   - Scenario replay.
   - Maintenance recommendations for operator review.

## Machine Learning Methodology

The predictive pipeline uses 20 selected sensor variables from the Petrobras 3W Dataset 2.0.0.

Each input window contains 60 consecutive observations. Six statistical features are extracted from every sensor:

- Last observed value
- Mean
- Standard deviation
- Minimum
- Maximum
- Temporal slope

This produces a 120-dimensional feature vector.

A Random Forest classifier predicts the operational class 15 observations beyond the end of the input window.

The dataset is separated at source-file level to reduce data leakage from overlapping temporal windows.

## Model Performance

The selected Random Forest model was evaluated on 3,216 saved test windows.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 93.84% |
| Balanced Accuracy | 88.84% |
| Macro F1-score | 87.44% |
| Weighted F1-score | 93.81% |
| Event Precision | 95.25% |
| Event Recall | 98.79% |
| Event F1-score | 96.99% |

These results represent the evaluated dataset test windows and should not be interpreted as proof of generalization to unseen physical wells.

## Technology Stack

**Machine Learning and Data Processing**
- Python
- Pandas
- NumPy
- Scikit-learn

**Analytical Dashboard**
- Streamlit
- Python visualization libraries

**Backend**
- FastAPI
- Uvicorn

**3D Frontend**
- React
- Vite
- Three.js
- React Three Fiber

**Dataset**
- Petrobras 3W Dataset 2.0.0

## Explainable AI

The framework implements local sensor-occlusion sensitivity analysis.

It compares the baseline event-risk prediction with predictions obtained after masking individual sensor channels.

The resulting signed risk variation helps identify which sensor channels increase or decrease the model's predicted event risk for a particular input scenario.

These results explain model behaviour and are not evidence of physical causality.

## Digital Twin Visualization

The 3D companion application provides:

- Interactive representative oil-well visualization.
- Selectable sensor markers.
- Sensor readings and engineering units where available.
- Predicted operational conditions.
- Event-risk indicators.
- Health-oriented monitoring score.
- Scenario replay.
- Sensor sensitivity ranking.
- Maintenance-oriented guidance.

The 3D wellhead is a representative software visualization rather than a physically synchronized or surveyed asset model.

## Running the Project

### Python Environment

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Streamlit Dashboard

Run the analytical dashboard from the project root:

```bash
streamlit run src/dashboard.py
```

### React 3D Companion

Navigate to the frontend directory:

```bash
cd frontend
npm install
npm run dev
```

### FastAPI Backend

Start the backend using the FastAPI application entry point configured in the project:

```bash
uvicorn <configured_module>:app --reload
```

The frontend and backend must be configured to communicate through the appropriate API endpoint.

## Research Scope and Limitations

This implementation is a research prototype.

- The current system uses historical dataset observations and illustrative scenario replay.
- Live oil-well telemetry integration has not been implemented.
- The health-oriented indicator is derived from predicted event risk and is not an independently validated physical health measurement.
- Remaining Useful Life (RUL) estimation is not implemented.
- Sensor-occlusion sensitivity does not establish causal fault localization.
- Maintenance recommendations require engineering review.
- Independent validation on unseen physical wells is required before operational deployment.

## Future Enhancements

- Real-time industrial sensor integration.
- Improved robustness against missing and faulty sensor readings.
- Independent well-level generalization testing.
- Risk calibration and alert evaluation.
- Knowledge-graph-based maintenance reasoning.
- Synchronized image and sensor-data integration.
- Remaining Useful Life estimation.

## Research Project

**Project Title:** Adaptive Cognitive Digital Twin Framework Using XAI for Predictive Maintenance of Critical Oil and Gas Assets

**Researcher:** Arshed Ayoob P P

**Programme:** M.Tech Computer Science and Engineering – Artificial Intelligence and Machine Learning

**Institution:** Vellore Institute of Technology (VIT)

**Supervisor:** Dr. Yoganand S

## Disclaimer

This repository is intended for academic research and demonstration purposes. It is not a certified industrial safety system and must not be used as a substitute for operational safety controls, engineering inspections, or established maintenance procedures.
