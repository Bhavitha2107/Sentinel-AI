
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
REPORT_PATH = ROOT / "motion_dataset_preparation_report.csv"
DUPLICATE_AUDIT_PATH = (
    Path(r"C:\Users\bhavi\Downloads")
    / "simulated+falls+and+daily+living+activities+data+set"
    / "raw_dataset_duplicate_audit.json"
)

N_SPLITS = 5
RANDOM_STATE = 42


def load_dataset():
    """Load the prepared feature dataset and identify its columns."""
    if not REPORT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset report not found: {REPORT_PATH}\n"
            "Check that motion_dataset_preparation_report.csv exists."
        )

    df = pd.read_csv(REPORT_PATH)

    # Find the target column.
    target_candidates = ["label", "target", "class", "activity_label"]
    target_col = next(
        (c for c in target_candidates if c in df.columns), None
    )
    if target_col is None:
        raise ValueError(
            f"Could not find target column. Available columns: {list(df.columns)}"
        )

    # Metadata columns must not be used as model features.
    metadata_candidates = {
        target_col,
        "volunteer",
        "volunteer_id",
        "subject",
        "subject_id",
        "activity",
        "activity_code",
        "repetition",
        "test",
        "test_id",
        "recording_id",
        "file_path",
        "source_file",
        "split",
    }
    metadata_cols = {c for c in df.columns if c.lower() in metadata_candidates}

    # Resolve the volunteer column.
    volunteer_col = next(
        (
            c for c in df.columns
            if c.lower() in {"volunteer", "volunteer_id", "subject", "subject_id"}
        ),
        None,
    )
    if volunteer_col is None:
        raise ValueError(
            "Could not find volunteer/subject ID column. "
            f"Available columns: {list(df.columns)}"
        )

    # Resolve optional descriptive columns.
    activity_col = next(
        (c for c in df.columns if c.lower() in {"activity_code", "activity"}),
        None,
    )
    repetition_col = next(
        (
            c for c in df.columns
            if c.lower() in {"repetition", "test", "test_id", "recording_id"}
        ),
        None,
    )

    # Only numeric feature columns are considered.
    feature_cols = [
        c for c in df.columns
        if c not in metadata_cols and pd.api.types.is_numeric_dtype(df[c])
    ]

    if not feature_cols:
        raise ValueError("No numeric feature columns found.")

    # Use acceleration features only for the smaller model.
    accel_cols = [
        c for c in feature_cols
        if "_acc_" in c.lower() or "_acc_magnitude_" in c.lower()
    ]
    if not accel_cols:
        raise ValueError(
            "No acceleration feature columns found. "
            "Check the feature names in the CSV."
        )

    # Confirm that the full model includes the acceleration features.
    print(f"Dataset rows: {len(df)}")
    print(f"Full-model features: {len(feature_cols)}")
    print(f"Acceleration-only features: {len(accel_cols)}")
    print(f"Target column: {target_col}")
    print(f"Volunteer column: {volunteer_col}")

    return (
        df,
        target_col,
        volunteer_col,
        activity_col,
        repetition_col,
        feature_cols,
        accel_cols,
    )


def build_duplicate_aware_groups(df, volunteer_col):
    """
    Build groups that keep volunteers connected by known duplicate recordings
    in the same validation fold. This requires the raw duplicate audit JSON.
    """
    if not DUPLICATE_AUDIT_PATH.exists():
        raise FileNotFoundError(
            f"Duplicate audit not found: {DUPLICATE_AUDIT_PATH}\n"
            "Run audit_raw_dataset_duplicates.py first."
        )

    with open(DUPLICATE_AUDIT_PATH, "r", encoding="utf-8") as f:
        audit = json.load(f)

    # Union-find across volunteer IDs.
    volunteers = df[volunteer_col].astype(str).unique().tolist()
    parent = {v: v for v in volunteers}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Handle audit schema variants defensively.
    duplicate_groups = (
        audit.get("duplicate_groups_detail")
        or audit.get("duplicate_groups")
        or audit.get("groups")
        or []
    )

    def collect_volunteers(item):
        found = set()

        if isinstance(item, dict):
            for key, value in item.items():
                key_lower = str(key).lower()

                if key_lower in {
                    "volunteer", "volunteer_id", "subject", "subject_id"
                }:
                    if isinstance(value, (str, int)):
                        found.add(str(value))

                if isinstance(value, dict):
                    found.update(collect_volunteers(value))
                elif isinstance(value, list):
                    for child in value:
                        if isinstance(child, (dict, list)):
                            found.update(collect_volunteers(child))
                        elif key_lower in {
                            "volunteers", "volunteer_ids", "subjects"
                        }:
                            found.add(str(child))

        elif isinstance(item, list):
            for child in item:
                found.update(collect_volunteers(child))

        return found

    for group in duplicate_groups:
        ids = sorted(collect_volunteers(group) & set(volunteers))
        for other in ids[1:]:
            union(ids[0], other)

    # Each volunteer gets the connected-component ID of its duplicate group.
    groups = df[volunteer_col].astype(str).map(find).to_numpy()

    print(f"Volunteers: {len(volunteers)}")
    print(f"Duplicate-aware group components: {len(set(groups))}")

    if len(set(groups)) < N_SPLITS:
        raise ValueError(
            f"Only {len(set(groups))} independent groups are available; "
            f"cannot run {N_SPLITS}-fold GroupKFold."
        )

    return groups


def make_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                min_samples_leaf=2,
            ),
        ),
    ])


def metrics_for(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "fall_precision": float(
            precision_score(y_true, y_pred, pos_label="fall", zero_division=0)
        ),
        "fall_recall": float(
            recall_score(y_true, y_pred, pos_label="fall", zero_division=0)
        ),
        "fall_f1": float(
            f1_score(y_true, y_pred, pos_label="fall", zero_division=0)
        ),
    }


def main():
    (
        df,
        target_col,
        volunteer_col,
        activity_col,
        repetition_col,
        full_cols,
        accel_cols,
    ) = load_dataset()

    y = df[target_col].astype(str).to_numpy()
    X_full = df[full_cols].replace([np.inf, -np.inf], np.nan)
    X_accel = df[accel_cols].replace([np.inf, -np.inf], np.nan)

    groups = build_duplicate_aware_groups(df, volunteer_col)

    # Confirm expected binary labels.
    if set(np.unique(y)) != {"daily_activity", "fall"}:
        raise ValueError(
            f"Expected labels daily_activity and fall, got: {sorted(set(y))}"
        )

    splitter = GroupKFold(n_splits=N_SPLITS)
    rows = []
    fold_summaries = []

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(X_full, y, groups), start=1
    ):
        print(f"\nFold {fold}/{N_SPLITS}")
        print(
            f"  Train rows: {len(train_idx)} | "
            f"Validation rows: {len(valid_idx)}"
        )

        full_model = make_model()
        accel_model = make_model()

        # Both models use exactly the same train and validation samples.
        full_model.fit(X_full.iloc[train_idx], y[train_idx])
        accel_model.fit(X_accel.iloc[train_idx], y[train_idx])

        pred_full = full_model.predict(X_full.iloc[valid_idx])
        pred_accel = accel_model.predict(X_accel.iloc[valid_idx])

        true = y[valid_idx]
        full_correct = pred_full == true
        accel_correct = pred_accel == true

        fold_summaries.append({
            "fold": fold,
            "full_model": metrics_for(true, pred_full),
            "acceleration_only": metrics_for(true, pred_accel),
            "validation_rows": int(len(valid_idx)),
            "full_correct_accel_wrong": int(
                np.sum(full_correct & ~accel_correct)
            ),
            "accel_correct_full_wrong": int(
                np.sum(accel_correct & ~full_correct)
            ),
            "both_correct": int(np.sum(full_correct & accel_correct)),
            "both_wrong": int(np.sum(~full_correct & ~accel_correct)),
        })

        for local_i, row_idx in enumerate(valid_idx):
            record = {
                "row_index": int(row_idx),
                "fold": fold,
                "true_label": true[local_i],
                "full_prediction": pred_full[local_i],
                "acceleration_prediction": pred_accel[local_i],
                "full_correct": bool(full_correct[local_i]),
                "acceleration_correct": bool(accel_correct[local_i]),
                "comparison": (
                    "full_only_correct"
                    if full_correct[local_i] and not accel_correct[local_i]
                    else "acceleration_only_correct"
                    if accel_correct[local_i] and not full_correct[local_i]
                    else "both_correct"
                    if full_correct[local_i] and accel_correct[local_i]
                    else "both_wrong"
                ),
                "volunteer": str(df.iloc[row_idx][volunteer_col]),
            }

            if activity_col:
                record["activity"] = str(df.iloc[row_idx][activity_col])
            if repetition_col:
                record["repetition"] = str(df.iloc[row_idx][repetition_col])

            rows.append(record)

        print(
            f"  Full accuracy: {fold_summaries[-1]['full_model']['accuracy']:.4f}"
        )
        print(
            "  Acceleration-only accuracy: "
            f"{fold_summaries[-1]['acceleration_only']['accuracy']:.4f}"
        )
        print(
            "  Full-only correct: "
            f"{fold_summaries[-1]['full_correct_accel_wrong']} | "
            "Acceleration-only correct: "
            f"{fold_summaries[-1]['accel_correct_full_wrong']}"
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    predictions_df = pd.DataFrame(rows)
    predictions_path = MODELS_DIR / "acceleration_vs_full_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    # Aggregate metrics from the out-of-fold predictions.
    overall = {}
    for model_name, prediction_col in [
        ("full_model", "full_prediction"),
        ("acceleration_only", "acceleration_prediction"),
    ]:
        overall[model_name] = metrics_for(
            predictions_df["true_label"].to_numpy(),
            predictions_df[prediction_col].to_numpy(),
        )

    comparison_counts = (
        predictions_df["comparison"].value_counts().to_dict()
    )

    # Summarize where model disagreements occur.
    disagreements = predictions_df[
        predictions_df["comparison"].isin([
            "full_only_correct", "acceleration_only_correct"
        ])
    ].copy()

    if "activity" in disagreements.columns:
        activity_summary = (
            disagreements.groupby(["activity", "comparison"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
            .to_dict(orient="records")
        )
    else:
        activity_summary = []

    volunteer_summary = (
        disagreements.groupby(["volunteer", "comparison"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .to_dict(orient="records")
    )

    report = {
        "purpose": (
            "Paired comparison using identical duplicate-aware "
            "GroupKFold validation samples."
        ),
        "n_splits": N_SPLITS,
        "dataset_rows": int(len(df)),
        "full_feature_count": int(len(full_cols)),
        "acceleration_feature_count": int(len(accel_cols)),
        "overall_oof_metrics": overall,
        "comparison_counts": {
            key: int(value) for key, value in comparison_counts.items()
        },
        "fold_summaries": fold_summaries,
        "disagreements_by_activity": activity_summary,
        "disagreements_by_volunteer": volunteer_summary,
        "caveat": (
            "These results describe this dataset and validation design only. "
            "They do not establish real-world fall-detection performance."
        ),
    }

    report_path = MODELS_DIR / "acceleration_vs_full_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n========== OVERALL OUT-OF-FOLD RESULTS ==========")
    for model_name, metrics in overall.items():
        print(f"\n{model_name}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")

    print("\n========== PAIRED CORRECTNESS COMPARISON ==========")
    for key, value in comparison_counts.items():
        print(f"  {key}: {value}")

    print("\nSaved files:")
    print(f"  {predictions_path}")
    print(f"  {report_path}")
    print("\nProduction model and dashboard were not modified.")


if __name__ == "__main__":
    main()
