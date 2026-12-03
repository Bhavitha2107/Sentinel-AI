
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

BASE = Path(__file__).resolve().parent
data = pd.read_csv(BASE / "motion_dataset_preparation_report.csv")
features = json.loads(
    (BASE / "models" / "motion_feature_names.json").read_text(
        encoding="utf-8"
    )
)

splitter = GroupShuffleSplit(
    n_splits=1, test_size=0.25, random_state=42
)
train_idx, test_idx = next(
    splitter.split(
        data[features],
        data["label"],
        groups=data["volunteer"],
    )
)

train = data.iloc[train_idx].copy()
test = data.iloc[test_idx].copy()

# Use a temporary key to locate identical feature vectors.
train_keys = train[features].apply(
    lambda row: tuple(row), axis=1
)
test_keys = test[features].apply(
    lambda row: tuple(row), axis=1
)

shared_keys = set(train_keys).intersection(set(test_keys))

print("Exact shared feature vectors:", len(shared_keys))

if shared_keys:
    train_matches = train.loc[train_keys.isin(shared_keys)].copy()
    test_matches = test.loc[test_keys.isin(shared_keys)].copy()

    columns = [
        c for c in [
            "volunteer", "label", "activity_code",
            "activity_folder", "test_folder"
        ]
        if c in data.columns
    ]

    print("\nMatching TRAINING records:")
    print(train_matches[columns].to_string(index=False))

    print("\nMatching TEST records:")
    print(test_matches[columns].to_string(index=False))

    output = BASE / "motion_train_test_duplicate_details.csv"

    train_matches.assign(split="train").to_csv(
        output, index=False
    )
    test_matches.assign(split="test").to_csv(
        output, mode="a", index=False, header=False
    )

    print("\nDetails saved to:", output)
else:
    print("No exact feature matches found.")
