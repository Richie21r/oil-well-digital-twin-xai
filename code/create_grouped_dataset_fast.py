"""Deprecated guard for the V1 fast grouped sampler."""
raise SystemExit(
    "Do not reuse the legacy grouped-sampling artifacts for final metrics. "
    "Run `python src/train_and_benchmark.py` against raw 3W files for a fresh, auditable split."
)
