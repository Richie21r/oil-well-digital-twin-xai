param(
  [string]$ProjectRoot = (Resolve-Path "..").Path
)
$env:DIGITAL_TWIN_PROJECT_ROOT = $ProjectRoot
python -m pip install -r .\backend\requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
