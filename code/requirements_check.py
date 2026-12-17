"""Display the local research environment before running the pipeline."""
import sys
import importlib

print("Python:", sys.version)
for name in ("numpy", "pandas", "sklearn", "pyarrow", "tensorflow", "streamlit", "plotly", "joblib"):
    try:
        module = importlib.import_module(name)
        print(f"{name}: {getattr(module, '__version__', 'available')}")
    except Exception as exc:
        print(f"{name}: MISSING/ERROR ({exc})")
