# Oil & Gas 3D Digital Twin Prototype (No Retraining)

A standalone Three.js + React frontend and FastAPI adapter for the existing Petrobras 3W Random Forest system.

## What this does
- Provides a rotatable, zoomable procedural 3D wellhead/production-path visualisation.
- Displays the current prediction, aggregate event risk, derived prototype health indicator, and sensor readings.
- Uses the existing saved model via `src/digital_twin_core.py` and `models/best_model.json`.
- Loads the existing `outputs/normal_reference.csv` as the starting reference window when available.
- Offers illustrative scenario controls. These perturb input values for a demonstrator and must be labelled as simulated.
- Does not train, fit, or overwrite model artifacts.

## Important limitations
- This is a research prototype, not live telemetry.
- The 3D geometry is representative, not a surveyed engineering model.
- Event risk is `1 - P(normal operation)`. The displayed health index is `100 * (1 - event risk)`, not validated physical asset health or remaining useful life.
- Recommendations are decision support, not autonomous work orders.
- Inspection images are not fused with the sensor model.
- File-level test separation does not establish generalization to unseen physical wells.
- The current inference cleaner in the existing project may be sensitive to extreme numerical inputs. Do not treat this prototype as safety-rated.

## 1. Put the folder beside your existing project
Recommended layout:
```text
OilGasDigitalTwin_V1_VisualStudio/
  src/digital_twin_core.py
  models/best_model.json
  models/random_forest_full.joblib
  models/scaler_full.joblib
  outputs/normal_reference.csv
  digital_twin_3d/                 <-- copy this folder here
```
If you keep it elsewhere, set `DIGITAL_TWIN_PROJECT_ROOT` to the existing project root.

## 2. Backend setup (Windows PowerShell)
Use the project's existing virtual environment where possible. From the `digital_twin_3d` folder:
```powershell
$env:DIGITAL_TWIN_PROJECT_ROOT = "C:\Users\ASUS\Downloads\OilGasDigitalTwin_V1_VisualStudio"
..\.\.venv\Scripts\python.exe -m pip install fastapi uvicorn
..\.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
If `digital_twin_3d` is inside the project root, the environment path is simply:
```powershell
..\.\.venv\Scripts\python.exe -m pip install fastapi uvicorn
..\.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Use the correct relative path to `.venv\Scripts\python.exe` for your actual folder layout.

## 3. Frontend setup
Requires Node.js 18+ and npm:
```powershell
cd frontend
npm install
npm run dev
```
Open the URL printed by Vite (usually `http://localhost:5173`).

## 4. Check the integration
- Backend health: `http://127.0.0.1:8000/api/status`
- API documentation: `http://127.0.0.1:8000/docs`
- Frontend: `http://localhost:5173`
- Confirm the model status says `loaded` before trusting model outputs.
- Use the same input window to compare this prototype's output with the existing dashboard/inference function.

## 5. Scenario controls
Scenarios apply small, explicit display/demo perturbations to a copied input window before inference. They do not alter saved files. They are not physical simulations and are not guaranteed to correspond to the named operational event. Start with `Normal replay` for integration testing.

## Notes
The backend intentionally refuses to fabricate prediction metrics when the model artifacts or reference window are missing. It reports the problem in `/api/status` and returns an error from `/api/predict` until compatible artifacts are available.
