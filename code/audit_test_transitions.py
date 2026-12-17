
"""Audit held-out event classification and class transitions.

Reads the existing selected-model test predictions only.
Does not retrain or modify any model.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "selected_model_test_predictions.csv"
OUTPUT = ROOT / "outputs"

FOCUS_CLASSES = [5, 6, 105, 106]
FOCUS_NAMES = {
    5: "Rapid productivity loss",
    6: "Quick restriction in PCK",
    105: "Transient rapid productivity loss",
    106: "Transient quick restriction in PCK",
}


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Test prediction file not found: {INPUT}")

    df = pd.read_csv(INPUT)

    required = [
        "source_file",
        "input_window_end_timestamp",
        "true_class",
        "predicted_class",
        "true_event_name",
        "predicted_event_name",
        "prediction_confidence",
        "event_risk",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["true_class"] = pd.to_numeric(
        df["true_class"], errors="coerce"
    )
    df["predicted_class"] = pd.to_numeric(
        df["predicted_class"], errors="coerce"
    )
    df["input_window_end_timestamp"] = pd.to_datetime(
        df["input_window_end_timestamp"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "source_file",
            "true_class",
            "predicted_class",
            "input_window_end_timestamp",
        ]
    ).copy()

    df["true_class"] = df["true_class"].astype(int)
    df["predicted_class"] = df["predicted_class"].astype(int)
    df["correct"] = df["true_class"] == df["predicted_class"]

    OUTPUT.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Per-class held-out test metrics
    # ---------------------------------------------------------
    metrics = []

    for cls in sorted(df["true_class"].unique()):
        truth = df["true_class"].eq(cls)
        pred = df["predicted_class"].eq(cls)

        tp = int((truth & pred).sum())
        fp = int((~truth & pred).sum())
        fn = int((truth & ~pred).sum())
        support = int(truth.sum())

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        metrics.append({
            "class_id": cls,
            "event_name": FOCUS_NAMES.get(cls, ""),
            "support": support,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(
        OUTPUT / "test_per_class_metrics_recomputed.csv",
        index=False,
    )

    print("\n========== HELD-OUT TEST SUMMARY ==========")
    print(f"Rows: {len(df):,}")
    print(f"Overall accuracy: {df['correct'].mean():.4f}")

    focus_metrics = metrics_df[
        metrics_df["class_id"].isin(FOCUS_CLASSES)
    ]
    print("\n========== CLASSES 5, 6, 105, 106 ==========")
    if focus_metrics.empty:
        print("None of the focus classes are present.")
    else:
        print(focus_metrics.to_string(index=False))

    # Confusion matrix for the focus classes: preserve predictions into
    # other classes too, rather than hiding errors outside the group.
    focused_rows = df[df["true_class"].isin(FOCUS_CLASSES)]
    confusion = pd.crosstab(
        focused_rows["true_class"],
        focused_rows["predicted_class"],
        rownames=["true_class"],
        colnames=["predicted_class"],
        dropna=False,
    )
    confusion.to_csv(
        OUTPUT / "test_confusion_focus_classes.csv"
    )

    print("\n========== FOCUS-CLASS CONFUSION MATRIX ==========")
    print(confusion.to_string())

    # Explicit predictions for the common confusion: true PCK restriction
    # but predicted rapid productivity loss, including transient labels.
    errors = df[
        df["true_class"].isin(FOCUS_CLASSES)
        & df["predicted_class"].isin(FOCUS_CLASSES)
        & ~df["correct"]
    ].copy()

    errors.to_csv(
        OUTPUT / "test_focus_class_misclassifications.csv",
        index=False,
    )

    print("\n========== FOCUS-CLASS MISCLASSIFICATIONS ==========")
    print(f"Misclassified rows in focus classes: {len(errors)}")

    if not errors.empty:
        print(
            errors[
                [
                    "source_file",
                    "input_window_end_timestamp",
                    "true_class",
                    "true_event_name",
                    "predicted_class",
                    "predicted_event_name",
                    "prediction_confidence",
                ]
            ].head(20).to_string(index=False)
        )

    # ---------------------------------------------------------
    # 2. Within-file adjacent sampled-window transitions
    # ---------------------------------------------------------
    # These are transitions between adjacent rows available in the saved
    # test-prediction table. They are not guaranteed to be one-sample
    # physical transitions: windows may have gaps.
    df = df.sort_values(
        ["source_file", "input_window_end_timestamp"]
    ).reset_index(drop=True)

    grouped = df.groupby("source_file", sort=False)

    df["previous_true_class"] = grouped["true_class"].shift(1)
    df["previous_predicted_class"] = grouped["predicted_class"].shift(1)
    df["previous_timestamp"] = grouped[
        "input_window_end_timestamp"
    ].shift(1)

    df["minutes_since_previous"] = (
        df["input_window_end_timestamp"] - df["previous_timestamp"]
    ).dt.total_seconds() / 60.0

    transitions = df[
        df["previous_true_class"].notna()
        & (df["true_class"] != df["previous_true_class"])
    ].copy()

    transitions["previous_true_class"] = (
        transitions["previous_true_class"].astype(int)
    )
    transitions["previous_predicted_class"] = (
        transitions["previous_predicted_class"].astype(int)
    )

    transitions["previous_prediction_correct"] = (
        transitions["previous_predicted_class"]
        == transitions["previous_true_class"]
    )
    transitions["new_state_prediction_correct"] = transitions["correct"]

    transitions["transition"] = (
        transitions["previous_true_class"].astype(str)
        + " -> "
        + transitions["true_class"].astype(str)
    )

    transitions.to_csv(
        OUTPUT / "test_class_transitions_detail.csv",
        index=False,
    )

    transition_summary = (
        transitions.groupby(
            ["previous_true_class", "true_class", "transition"],
            dropna=False,
        )
        .agg(
            transition_count=("correct", "size"),
            new_state_accuracy=("new_state_prediction_correct", "mean"),
            previous_state_accuracy=("previous_prediction_correct", "mean"),
            median_gap_minutes=("minutes_since_previous", "median"),
        )
        .reset_index()
        .sort_values("transition_count", ascending=False)
    )

    transition_summary.to_csv(
        OUTPUT / "test_class_transition_summary.csv",
        index=False,
    )

    # Specifically inspect stable/transient relationships for event family 5/6.
    family_transitions = transitions[
        transitions["previous_true_class"].isin(FOCUS_CLASSES)
        & transitions["true_class"].isin(FOCUS_CLASSES)
    ]

    print("\n========== ADJACENT-SAMPLED-WINDOW TRANSITIONS ==========")
    print(f"Total observed class transitions: {len(transitions)}")
    print(
        "Transitions involving classes 5/6/105/106: "
        f"{len(family_transitions)}"
    )

    print("\nMost frequent transition pairs:")
    if transition_summary.empty:
        print("No class transitions found in saved test predictions.")
    else:
        print(transition_summary.head(25).to_string(index=False))

    print("\nSaved audit files:")
    for name in [
        "test_per_class_metrics_recomputed.csv",
        "test_confusion_focus_classes.csv",
        "test_focus_class_misclassifications.csv",
        "test_class_transitions_detail.csv",
        "test_class_transition_summary.csv",
    ]:
        print(f"  {OUTPUT / name}")


if __name__ == "__main__":
    main()
