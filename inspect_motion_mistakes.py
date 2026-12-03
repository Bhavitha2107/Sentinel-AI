
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

PREDICTIONS_PATH = MODELS_DIR / "acceleration_vs_full_predictions.csv"
DATASET_PATH = ROOT / "motion_dataset_preparation_report.csv"


def main():
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(f"Missing file: {PREDICTIONS_PATH}")

    predictions = pd.read_csv(PREDICTIONS_PATH)
    dataset = pd.read_csv(DATASET_PATH)

    # Find all samples where at least one model was incorrect.
    mistakes = predictions[
        (predictions["full_correct"] == False)
        | (predictions["acceleration_correct"] == False)
    ].copy()

    print("\n========== MISTAKE SUMMARY ==========")
    print(f"Total samples examined: {len(predictions)}")
    print(f"Samples where at least one model was wrong: {len(mistakes)}")

    if mistakes.empty:
        print("No mistakes found.")
        return

    # Add original dataset information using the saved row index.
    mistakes["row_index"] = mistakes["row_index"].astype(int)

    metadata_cols = [
        col for col in [
            "volunteer", "activity_code", "activity",
            "label", "repetition", "test"
        ]
        if col in dataset.columns
    ]

    dataset_details = dataset[metadata_cols].copy()
    dataset_details["row_index"] = dataset_details.index

    # Avoid duplicating columns already present in predictions.
    extra_cols = [
        col for col in metadata_cols
        if col not in mistakes.columns and col != "label"
    ]

    mistakes = mistakes.merge(
        dataset_details[["row_index"] + extra_cols],
        on="row_index",
        how="left",
    )

    # Identify the kind of disagreement or shared mistake.
    print("\n========== INDIVIDUAL MISTAKES ==========")
    display_cols = [
        col for col in [
            "row_index", "fold", "volunteer", "activity_code",
            "activity", "repetition", "true_label",
            "full_prediction", "acceleration_prediction",
            "comparison"
        ]
        if col in mistakes.columns
    ]

    print(mistakes[display_cols].to_string(index=False))

    # Summarize which activities account for the mistakes.
    activity_col = next(
        (c for c in ["activity_code", "activity"] if c in mistakes.columns),
        None,
    )

    if activity_col:
        print("\n========== MISTAKES BY ACTIVITY ==========")
        print(
            mistakes.groupby([activity_col, "comparison"])
            .size()
            .unstack(fill_value=0)
            .to_string()
        )

    if "volunteer" in mistakes.columns:
        print("\n========== MISTAKES BY VOLUNTEER ==========")
        print(
            mistakes.groupby(["volunteer", "comparison"])
            .size()
            .unstack(fill_value=0)
            .to_string()
        )

    output_path = MODELS_DIR / "motion_mistake_analysis.csv"
    mistakes.to_csv(output_path, index=False)

    print(f"\nDetailed results saved to: {output_path}")
    print("No model or dashboard files were modified.")


if __name__ == "__main__":
    main()

