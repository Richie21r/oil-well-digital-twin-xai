"""Inspect raw 3W instance schema, class/state coverage and candidate sensors."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

from digital_twin_core import DATA_ROOT, FULL_SENSOR_SET, CORE_SENSOR_SET, list_instances


def main():
    files = list_instances(DATA_ROOT)
    if not files:
        raise FileNotFoundError(f"No Parquet/CSV instances found under {DATA_ROOT}")
    print("3W dataset diagnosis")
    print(f"Root: {DATA_ROOT}")
    print(f"Instances: {len(files):,}")
    counts = Counter()
    per_class_files = defaultdict(set)
    schema_seen = set()
    rows_summary = []
    for i, path in enumerate(files, 1):
        try:
            if path.suffix.lower() == ".parquet":
                target = pd.read_parquet(path, columns=[c for c in ("class", "state")])
                schema = set(pq.ParquetFile(path).schema.names) if pq is not None else set(target.columns)
            else:
                target = pd.read_csv(path, usecols=lambda c: c in ("class", "state"))
                schema = set(pd.read_csv(path, nrows=0).columns)
            schema_seen |= schema
            classes = pd.to_numeric(target.get("class", pd.Series(dtype=float)), errors="coerce").dropna().astype(int)
            counts.update(classes.tolist())
            for label in classes.unique():
                per_class_files[int(label)].add(path.relative_to(DATA_ROOT).as_posix())
            states = pd.to_numeric(target.get("state", pd.Series(dtype=float)), errors="coerce").dropna().value_counts()
            rows_summary.append({
                "relative_file": path.relative_to(DATA_ROOT).as_posix(),
                "row_count": len(target),
                "class_ids": ",".join(map(str, sorted(classes.unique().tolist()))),
                "state_values": ",".join(map(str, sorted(states.index.tolist()))),
                "error": "",
            })
        except Exception as exc:
            rows_summary.append({"relative_file": str(path), "row_count": 0, "class_ids": "", "state_values": "", "error": str(exc)})
        if i % 200 == 0 or i == len(files):
            print(f"Read {i:,}/{len(files):,} instance labels")
    print("\nColumns observed:")
    for c in sorted(schema_seen):
        print(f"  {c}")
    print("\nLabel row counts:")
    for label, count in sorted(counts.items()):
        print(f"  class {label:>3}: rows={count:,}; instances={len(per_class_files[label]):,}")
    print("\nConfigured full sensors missing from global schema:", [x for x in FULL_SENSOR_SET if x not in schema_seen])
    print("Configured compact sensors missing from global schema:", [x for x in CORE_SENSOR_SET if x not in schema_seen])
    out = Path(__file__).resolve().parents[1] / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_summary).to_csv(out / "dataset_diagnosis.csv", index=False)
    print(f"\nSaved per-instance diagnosis to {out / 'dataset_diagnosis.csv'}")
    print("Note: target columns `class` and `state` must not be passed in as sensor inputs.")


if __name__ == "__main__":
    main()
