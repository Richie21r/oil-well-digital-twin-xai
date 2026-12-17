"""Deprecated guard: use the new audited file-level benchmark pipeline."""
raise SystemExit(
    "Pre-generated grouped samples are no longer the model-training source. "
    "Use raw 3W Parquet instances and run `python src/train_and_benchmark.py`; "
    "the script creates a file-level train/validation/test split and records the manifest."
)
