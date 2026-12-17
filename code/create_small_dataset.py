"""Deprecated guard: do not use random row splits for the final experiment."""
raise SystemExit(
    "This old row-random-split generator is disabled for final evaluation. "
    "The updated pipeline reads raw 3W instances and splits whole source files: "
    "run `python src/train_and_benchmark.py`."
)
