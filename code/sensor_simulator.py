
"""
Dataset-derived sensor replay for the Oil & Gas Digital Twin.

Normal:
    Replays a contiguous class-0 reference segment.

Fault scenarios:
    Replays real labelled sequences from the TRAINING split of the 3W dataset.
    Fault labels are used to select the demonstration sequence, never as model
    input features.

This is a recorded-data demonstration, not live industrial telemetry or
independent validation of the trained model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from digital_twin_core import DATA_ROOT, MODEL_DIR, OUTPUT_DIR


SCENARIOS = {
    "Normal reference replay": "normal",
    "Production choke restriction (3W replay)": "pck_restriction",
    "Flow instability (3W replay)": "flow_instability",
    "DHSV closure (3W replay)": "dhsv_closure",
    "Production-line hydrate pattern (3W replay)": "hydrate_production",
    "Service-line hydrate pattern (3W replay)": "hydrate_service",
}

# 3W class IDs:
# 2  = Spurious closure of DHSV
# 4  = Flow instability
# 6  = Quick restriction in PCK
# 8  = Hydrate in production line
# 9  = Hydrate in service line
# 102, 106, 108, 109 are their corresponding transient classes.
EVENT_CLASSES = {
    "pck_restriction": (6, 106),
    "flow_instability": (4,),
    "dhsv_closure": (2, 102),
    "hydrate_production": (8, 108),
    "hydrate_service": (9, 109),
}

NORMAL_SCENARIO = "normal"
DEFAULT_SEED = 20261020


class SensorSimulator:
    def __init__(
        self,
        feature_columns: Iterable[str],
        seed: int = DEFAULT_SEED,
        reference_path: str | Path | None = None,
        profile_path: str | Path | None = None,
    ):
        self.features = list(feature_columns)
        self.rng = np.random.default_rng(seed)
        self.seed = seed

        if not self.features:
            raise ValueError("No model sensor features were supplied.")

        if len(self.features) != len(set(self.features)):
            raise ValueError("Duplicate model sensor features were supplied.")

        self.project_root = Path(__file__).resolve().parents[1]
        self.data_root = Path(DATA_ROOT).resolve()
        self.output_dir = Path(OUTPUT_DIR)
        self.model_dir = Path(MODEL_DIR)

        self.reference_path = Path(
            reference_path or self.output_dir / "normal_reference.csv"
        )
        self.profile_path = Path(
            profile_path or self.output_dir / "sensor_reference.json"
        )

        if not self.reference_path.exists():
            raise FileNotFoundError(
                f"Normal reference not found: {self.reference_path}"
            )

        self.reference = pd.read_csv(self.reference_path)

        if "_reference_block" not in self.reference.columns:
            raise ValueError(
                "normal_reference.csv must contain '_reference_block'."
            )

        missing = [
            tag for tag in self.features
            if tag not in self.reference.columns
        ]
        if missing:
            raise ValueError(
                "Missing model sensors in normal reference: "
                + ", ".join(missing)
            )

        for tag in self.features:
            self.reference[tag] = pd.to_numeric(
                self.reference[tag], errors="coerce"
            )

        self.reference[self.features] = self.reference[
            self.features
        ].replace([np.inf, -np.inf], np.nan)

        bad = self.reference[self.features].isna().sum()
        bad = bad[bad > 0]
        if not bad.empty:
            raise ValueError(
                "Normal reference contains invalid sensor values. "
                "Regenerate or clean it first:\n" + bad.to_string()
            )

        self.blocks = []
        for block_id, block in self.reference.groupby(
            "_reference_block", sort=True
        ):
            block = block.reset_index(drop=True)
            if len(block) >= 2:
                self.blocks.append((str(block_id), block))

        if not self.blocks:
            raise ValueError("No usable normal-reference blocks.")

        metadata_path = self.model_dir / "best_model.json"
        metadata = {}
        if metadata_path.exists():
            metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )

        self.window = int(metadata.get("window", 60))
        self.horizon = int(metadata.get("forecast_horizon", 15))

        if self.window < 1 or self.horizon < 1:
            raise ValueError("Invalid model window or forecast horizon.")

        self.scenario = NORMAL_SCENARIO
        self.block_id = ""
        self.block = pd.DataFrame()
        self.cursor = 0
        self.counter = 0
        self.source_file = "normal_reference.csv"
        self.target_class = 0
        self.target_position = None

        self._set_normal_block(self.window)

    @staticmethod
    def _normalise_scenario(scenario: str) -> str:
        if scenario in SCENARIOS:
            return SCENARIOS[scenario]

        if scenario == NORMAL_SCENARIO or scenario in EVENT_CLASSES:
            return scenario

        raise ValueError(
            f"Unknown scenario {scenario!r}. "
            f"Available scenarios: {list(SCENARIOS)}"
        )

    def _set_normal_block(self, window_length: int) -> None:
        eligible = [
            (block_id, block)
            for block_id, block in self.blocks
            if len(block) >= window_length
        ]

        if not eligible:
            raise ValueError(
                f"No normal reference block has {window_length} rows."
            )

        eligible.sort(key=lambda item: item[0])

        selected = next(
            (item for item in eligible if item[0] == "block_0000"),
            eligible[0],
        )

        self.block_id, self.block = selected
        self.block = self.block.reset_index(drop=True)
        self.source_file = "normal_reference.csv"
        self.target_class = 0
        self.target_position = None

    def _train_files(self) -> list[Path]:
        """
        Read only the training-file manifest so scenario demonstrations
        do not use validation or test files.
        """
        manifest_path = self.output_dir / "split_manifest.json"

        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Missing {manifest_path}. Run the V2 benchmark first."
            )

        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        entries = manifest.get("train", [])
        if not entries:
            raise ValueError(
                "The saved split manifest has no training files."
            )

        resolved = []
        for entry in entries:
            path = Path(entry)

            if path.is_absolute():
                candidate = path
            else:
                options = [
                    self.data_root / path,
                    self.project_root / path,
                    Path.cwd() / path,
                ]
                candidate = next(
                    (p for p in options if p.exists()),
                    options[0],
                )

            if candidate.exists() and candidate.suffix.lower() == ".parquet":
                resolved.append(candidate.resolve())

        if not resolved:
            raise FileNotFoundError(
                "No training Parquet files from split_manifest.json "
                "could be resolved."
            )

        return sorted(set(resolved))

    def _cache_path(self, scenario: str, window_length: int) -> Path:
        return self.output_dir / (
            f"scenario_replay_{scenario}"
            f"_w{window_length}_h{self.horizon}.csv"
        )

    def _clean_segment(self, frame: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing/corrupt values without applying artificial noise.
        Valid recorded readings remain unchanged.
        """
        x = frame[self.features].copy()

        for tag in self.features:
            x[tag] = pd.to_numeric(x[tag], errors="coerce")

        x = x.replace([np.inf, -np.inf], np.nan)

        # Interpolate only short gaps within this actual recorded segment.
        x = x.interpolate(
            method="linear",
            limit=3,
            limit_direction="both",
        )

        # Fallback is the median from the training normal reference.
        medians = self.reference[self.features].median()
        x = x.fillna(medians).fillna(0.0)

        values = x.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(
                "Could not produce finite model sensor inputs."
            )

        return pd.DataFrame(
            values,
            columns=self.features,
            index=frame.index,
        )

    @staticmethod
    def _class_runs(labels: np.ndarray, target_class: int):
        """Yield start/end positions of contiguous target-class runs."""
        mask = labels == target_class

        starts = np.flatnonzero(
            mask & ~np.r_[False, mask[:-1]]
        )
        ends = np.flatnonzero(
            mask & ~np.r_[mask[1:], False]
        )

        return list(zip(starts.tolist(), ends.tolist()))

    def _build_event_replay(
        self,
        scenario: str,
        window_length: int,
    ) -> pd.DataFrame:
        """Find an actual training sequence whose forecast target is the event."""
        cache_path = self._cache_path(scenario, window_length)

        if cache_path.exists():
            cached = pd.read_csv(cache_path)
            required = (
                self.features
                + [
                    "_source_class",
                    "_source_file",
                    "_target_class",
                    "_target_position",
                ]
            )

            if all(c in cached.columns for c in required):
                target_position = int(cached["_target_position"].iloc[0])
                expected_position = window_length + self.horizon - 1

                if (
                    len(cached) >= window_length
                    and target_position == expected_position
                ):
                    self.block_id = scenario
                    self.source_file = str(
                        cached["_source_file"].iloc[0]
                    )
                    self.target_class = int(
                        cached["_target_class"].iloc[0]
                    )
                    self.target_position = target_position
                    return cached.reset_index(drop=True)

        target_classes = EVENT_CLASSES[scenario]
        target_offset = window_length + self.horizon - 1
        stream_after_target = max(60, window_length)

        candidates = []

        print(
            f"Finding recorded 3W sequences for scenario {scenario!r}...",
            flush=True,
        )

        # Scan class columns first. Read all sensor data only when a
        # file contains one of the desired event labels.
        for file_number, path in enumerate(self._train_files(), start=1):
            try:
                labels_df = pd.read_parquet(path, columns=["class"])
            except Exception as exc:
                print(f"Skipping unreadable labels in {path}: {exc}")
                continue

            raw_labels = pd.to_numeric(
                labels_df["class"], errors="coerce"
            ).fillna(-999).to_numpy(dtype=np.int64)

            for priority, class_id in enumerate(target_classes):
                for run_start, run_end in self._class_runs(
                    raw_labels, class_id
                ):
                    # The class label for an input window must be located
                    # exactly `horizon` observations after the window end.
                    target_idx = max(run_start, target_offset)

                    if target_idx > run_end:
                        continue

                    if target_idx - target_offset < 0:
                        continue

                    if target_idx >= len(raw_labels):
                        continue

                    candidates.append({
                        "path": path,
                        "priority": priority,
                        "class_id": int(class_id),
                        "run_start": int(run_start),
                        "run_end": int(run_end),
                        "target_idx": int(target_idx),
                        "run_length": int(run_end - run_start + 1),
                        "row_count": int(len(raw_labels)),
                    })

            if file_number % 250 == 0:
                print(
                    f"Scanned {file_number} training files for labels...",
                    flush=True,
                )

        if not candidates:
            raise RuntimeError(
                f"No suitable labelled training instances found for "
                f"{scenario!r} (classes {target_classes})."
            )

        # Prefer the primary event class over a transient class.
        # Within each class, prefer a long event run with sufficient
        # recorded data for a meaningful streaming demonstration.
        candidates.sort(
            key=lambda c: (
                c["priority"],
                -c["run_length"],
                -c["row_count"],
                str(c["path"]),
            )
        )

        errors = []

        for candidate in candidates:
            path = candidate["path"]
            target_idx = candidate["target_idx"]
            class_id = candidate["class_id"]

            start_idx = target_idx - target_offset
            end_idx = min(
                candidate["row_count"],
                target_idx + stream_after_target + 1,
            )

            if end_idx - start_idx < window_length:
                continue

            columns = self.features + ["class"]

            try:
                source = pd.read_parquet(path, columns=columns)
            except Exception as exc:
                errors.append(f"{path}: {exc}")
                continue

            labels = pd.to_numeric(
                source["class"], errors="coerce"
            ).fillna(-999).to_numpy(dtype=np.int64)

            if labels[target_idx] != class_id:
                continue

            segment = source.iloc[start_idx:end_idx].copy()
            cleaned = self._clean_segment(segment)

            # Preserve label/source metadata for audit only. Neither
            # metadata field is returned as a model feature.
            cleaned["_source_class"] = labels[start_idx:end_idx]
            cleaned["_source_file"] = str(path)
            cleaned["_target_class"] = class_id
            cleaned["_target_position"] = target_offset

            cleaned.to_csv(cache_path, index=False)

            self.block_id = scenario
            self.source_file = str(path)
            self.target_class = int(class_id)
            self.target_position = target_offset

            print(
                f"Selected recorded replay: {path.name}; "
                f"target class={class_id}; target position={target_offset}",
                flush=True,
            )

            return cleaned.reset_index(drop=True)

        raise RuntimeError(
            f"Found class labels for {scenario!r}, but could not load a "
            f"valid sensor segment. Details: {errors[:3]}"
        )

    def start(
        self,
        scenario: str = NORMAL_SCENARIO,
        window_length: int = 60,
    ) -> pd.DataFrame:
        """
        Reset the selected feed and return its initial model window.

        For abnormal scenarios, the recorded target class is positioned
        exactly `horizon` observations after the initial window's end.
        """
        if window_length < 1:
            raise ValueError("window_length must be at least 1.")

        scenario = self._normalise_scenario(scenario)
        self.scenario = scenario
        self.window = window_length

        if scenario == NORMAL_SCENARIO:
            self._set_normal_block(window_length)
        else:
            self.block = self._build_event_replay(
                scenario,
                window_length,
            )

        if len(self.block) < window_length:
            raise RuntimeError(
                "The selected replay is too short for the model window."
            )

        self.cursor = window_length
        self.counter = 0

        return self.block.loc[
            : window_length - 1, self.features
        ].copy().reset_index(drop=True)

    def next_reading(
        self,
        scenario: str | None = None,
    ) -> dict[str, float]:
        """Return the next recorded sensor reading."""
        if scenario is not None:
            requested = self._normalise_scenario(scenario)

            if requested != self.scenario:
                self.start(
                    requested,
                    window_length=self.window,
                )

        if self.cursor >= len(self.block):
            # Repeat the same demonstration segment after its end.
            self.cursor = 0

        row = self.block.loc[self.cursor, self.features]
        values = {
            tag: float(row[tag])
            for tag in self.features
        }

        self.cursor += 1
        self.counter += 1
        return values
