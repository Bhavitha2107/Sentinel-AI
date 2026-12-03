
from pathlib import Path
from collections import defaultdict
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "motion_dataset_preparation_report.csv"
FEATURES_PATH = BASE / "models" / "motion_feature_names.json"
AUDIT_PATH = Path(
    r"C:\Users\bhavi\Downloads\simulated+falls+and+daily+living+activities+data+set\raw_dataset_duplicate_audit.json"
)

REPORT_PATH = BASE / "models" / "motion_cross_validation_report.json"
PREDICTIONS_PATH = BASE / "models" / "motion_cross_validation_predictions.csv"

N_SPLITS = 5
LABELS = ["daily_activity", "fall"]


def norm(value):
    if pd.isna(value):
        return ""
    value = str(value).strip()
    return value[:-2] if value.endswith(".0") else value


def build_volunteer_groups(volunteers, audit):
    """Keep volunteers connected by identical raw recordings together."""
    parent = {v: v for v in volunteers}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    def union(a, b):
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for records in audit.get("duplicate_groups_detail", []):
        present = [
            norm(record.get("volunteer"))
            for record in records
        ]
        present = [v for v in present if v in parent]

        if len(present) > 1:
            first = present[0]
            for other in present[1:]:
                union(first, other)

    roots = {v: find(v) for v in volunteers}
    return roots


def main():
    for path in [DATA_PATH, FEATURES_PATH, AUDIT_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    data = pd.read_csv(DATA_PATH)
    features = json.loads(
        FEATURES_PATH.read_text(encoding="utf-8")
    )
    audit = json.loads(
        AUDIT_PATH.read_text(encoding="utf-8")
    )

    required = {"label", "volunteer"}
    if not required.issubset(data.columns):
        raise ValueError("Dataset report must contain label and volunteer.")

    missing_features = [f for f in features if f not in data.columns]
    if missing_features:
        raise ValueError(
            f"Feature columns missing from dataset: {missing_features[:10]}"
        )

    # Exclude rows with invalid labels or missing volunteer IDs.
    data = data.loc[
        data["label"].isin(LABELS) & data["volunteer"].notna()
    ].copy()

    X = data[features].replace([np.inf, -np.inf], np.nan)
    y = data["label"].astype(str).reset_index(drop=True)
    X = X.reset_index(drop=True)
    data = data.reset_index(drop=True)

    volunteers = data["volunteer"].map(norm).tolist()
    unique_volunteers = sorted(set(volunteers))

    roots = build_volunteer_groups(unique_volunteers, audit)
    groups = np.array([roots[v] for v in volunteers])

    component_count = len(set(groups))
    print("=" * 65)
    print("5-FOLD MOTION MODEL CROSS-VALIDATION")
    print("=" * 65)
    print("Dataset samples:", len(data))
    print("Features:", len(features))
    print("Unique volunteers:", len(unique_volunteers))
    print("Volunteer components after duplicate grouping:", component_count)

    if component_count < N_SPLITS:
        raise ValueError(
            f"Only {component_count} independent volunteer components "
            f"remain; cannot create {N_SPLITS} grouped folds."
        )

    cv = GroupKFold(n_splits=N_SPLITS)
    fold_results = []
    prediction_frames = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups=groups), start=1
    ):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        train_volunteers = set(
            data.iloc[train_idx]["volunteer"].map(norm)
        )
        test_volunteers = set(
            data.iloc[test_idx]["volunteer"].map(norm)
        )

        if train_volunteers & test_volunteers:
            raise RuntimeError("Volunteer overlap detected between folds.")

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
                min_samples_leaf=2,
            )),
        ])

        model.fit(X_train, y_train)
        predicted = model.predict(X_test)

        cm = confusion_matrix(y_test, predicted, labels=LABELS)

        result = {
            "fold": fold,
            "train_samples": int(len(train_idx)),
            "validation_samples": int(len(test_idx)),
            "train_volunteers": sorted(train_volunteers),
            "validation_volunteers": sorted(test_volunteers),
            "accuracy": float(accuracy_score(y_test, predicted)),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_test, predicted)
            ),
            "fall_precision": float(
                precision_score(
                    y_test, predicted, pos_label="fall", zero_division=0
                )
            ),
            "fall_recall": float(
                recall_score(
                    y_test, predicted, pos_label="fall", zero_division=0
                )
            ),
            "fall_f1": float(
                f1_score(
                    y_test, predicted, pos_label="fall", zero_division=0
                )
            ),
            "confusion_matrix_labels": LABELS,
            "confusion_matrix": cm.tolist(),
        }
        fold_results.append(result)

        frame = data.iloc[test_idx][
            [
                c for c in [
                    "volunteer", "activity_code",
                    "activity_folder", "test_folder", "label"
                ] if c in data.columns
            ]
        ].copy()
        frame["fold"] = fold
        frame["predicted_label"] = predicted
        frame["correct"] = y_test.to_numpy() == predicted
        prediction_frames.append(frame)

        print(
            f"\nFold {fold}: "
            f"accuracy={result['accuracy']:.4f}, "
            f"balanced_accuracy={result['balanced_accuracy']:.4f}, "
            f"fall_recall={result['fall_recall']:.4f}, "
            f"fall_f1={result['fall_f1']:.4f}"
        )
        print("Validation volunteers:", sorted(test_volunteers))

    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "fall_precision",
        "fall_recall",
        "fall_f1",
    ]

    summary = {}
    for metric in metric_names:
        values = [fold[metric] for fold in fold_results]
        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
            "per_fold": values,
        }

    report = {
        "method": (
            "5-fold GroupKFold; volunteers connected by duplicated raw "
            "recording signatures are kept in the same fold."
        ),
        "temporary_models_only": True,
        "saved_production_model_modified": False,
        "samples": int(len(data)),
        "feature_count": int(len(features)),
        "unique_volunteers": unique_volunteers,
        "volunteer_component_count": component_count,
        "folds": fold_results,
        "summary_mean_and_std": summary,
        "limitations": (
            "Results depend on this dataset and duplicate audit. Grouping "
            "known duplicate recordings reduces one leakage risk but does "
            "not establish real-world fall-detection performance."
        ),
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        PREDICTIONS_PATH, index=False
    )

    print("\n" + "=" * 65)
    print("CROSS-VALIDATION SUMMARY (mean ± standard deviation)")
    print("=" * 65)
    for metric, values in summary.items():
        print(
            f"{metric:20s}: "
            f"{values['mean']:.4f} ± {values['std']:.4f}"
        )

    print("\nSaved report:", REPORT_PATH)
    print("Saved predictions:", PREDICTIONS_PATH)
    print("The existing saved model was not modified.")


if __name__ == "__main__":
    main()
