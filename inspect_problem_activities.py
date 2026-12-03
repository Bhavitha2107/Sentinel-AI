
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "motion_dataset_preparation_report.csv"
MISTAKES_PATH = ROOT / "models" / "motion_mistake_analysis.csv"

def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    if not MISTAKES_PATH.exists():
        raise FileNotFoundError(f"Mistake report not found: {MISTAKES_PATH}")

    df = pd.read_csv(DATASET_PATH)
    mistakes = pd.read_csv(MISTAKES_PATH)

    print("\n========== DATASET COLUMNS ==========")
    print(df.columns.tolist())

    print("\n========== ACTIVITIES 815 AND 903 ==========")

    activity_col = next(
        (c for c in df.columns if c.lower() in {"activity_code", "activity"}),
        None,
    )

    if activity_col is None:
        print("No activity column found in the dataset.")
        return

    for code in [815, 903]:
        subset = df[df[activity_col].astype(str).str.startswith(str(code))]

        print(f"\nActivity {code}: {len(subset)} samples")

        if "label" in subset.columns:
            print("Label counts:")
            print(subset["label"].value_counts().to_string())

        if "volunteer" in subset.columns:
            print("Volunteer counts:")
            print(subset["volunteer"].value_counts().to_string())

    print("\n========== ERRORS FOR THESE ACTIVITIES ==========")

    if "activity_code" in mistakes.columns:
        problem_rows = mistakes[
            mistakes["activity_code"].astype(str).isin(["815", "903"])
        ]
    elif "activity" in mistakes.columns:
        problem_rows = mistakes[
            mistakes["activity"].astype(str).isin(["815", "903"])
        ]
    else:
        print("No activity column found in the mistake report.")
        return

    print(problem_rows.to_string(index=False))

    output = ROOT / "models" / "problem_activity_errors.csv"
    problem_rows.to_csv(output, index=False)

    print(f"\nSaved error subset to: {output}")
    print(
        "\nNote: this script identifies dataset patterns only; "
        "it does not retrain or modify any model."
    )

if __name__ == "__main__":
    main()
