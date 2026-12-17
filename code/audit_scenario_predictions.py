
from digital_twin_core import load_bundle, predict_window
from sensor_simulator import SensorSimulator, SCENARIOS


def main():
    bundle = load_bundle()

    simulator = SensorSimulator(
        bundle.feature_columns,
        seed=20261020,
    )

    print("\n===== SCENARIO FORECAST AUDIT =====")
    print("Model window:", bundle.window)
    print("Forecast horizon:", bundle.horizon)
    print()

    rows = []

    for display_name, scenario_key in SCENARIOS.items():
        print(f"Testing: {display_name}", flush=True)

        try:
            window = simulator.start(
                scenario_key,
                window_length=bundle.window,
            )

            result = predict_window(bundle, window)

            expected = (
                0 if scenario_key == "normal"
                else simulator.target_class
            )

            predicted = int(result["predicted_class"])
            labels = list(result["class_labels"])
            probabilities = list(result["probabilities"])

            expected_probability = (
                float(probabilities[labels.index(expected)])
                if expected in labels else None
            )

            row = {
                "scenario": display_name,
                "target_class": expected,
                "predicted_class": predicted,
                "predicted_event": result["predicted_event"],
                "target_probability": expected_probability,
                "event_risk": float(result["event_risk"]),
                "confidence": float(result["prediction_confidence"]),
                "correct": predicted == expected,
                "source_file": simulator.source_file,
            }

            rows.append(row)

            print("  Target class:", expected)
            print("  Predicted:", predicted, "-", result["predicted_event"])
            print(f"  Event risk: {row['event_risk']:.1%}")
            print(f"  Confidence: {row['confidence']:.1%}")
            print("  Correct target prediction:", row["correct"])
            print()

        except Exception as exc:
            print(f"  FAILED: {type(exc).__name__}: {exc}\n")

            rows.append({
                "scenario": display_name,
                "error": f"{type(exc).__name__}: {exc}",
            })

    import pandas as pd
    from digital_twin_core import OUTPUT_DIR

    report = pd.DataFrame(rows)
    output_path = OUTPUT_DIR / "scenario_forecast_audit.csv"
    report.to_csv(output_path, index=False)

    print("\n===== SUMMARY =====")
    columns = [
        c for c in [
            "scenario",
            "target_class",
            "predicted_class",
            "event_risk",
            "confidence",
            "correct",
            "error",
        ]
        if c in report.columns
    ]

    print(report[columns].to_string(index=False))
    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
