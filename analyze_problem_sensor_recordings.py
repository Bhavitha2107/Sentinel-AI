
from pathlib import Path
import numpy as np
import pandas as pd

DATASET_ROOT = Path(
    r"C:\Users\bhavi\Downloads\simulated+falls+and+daily+living+activities+data+set\Tests"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SENSORS = {
    "340506": "head",
    "340527": "chest",
    "340535": "waist",
    "340537": "right_wrist",
    "340539": "right_thigh",
    "340540": "right_ankle",
}

RECORDINGS = [
    {"volunteer": "206", "activity": "903", "label": "fall",
     "tests": [1, 2, 3, 4]},
    {"volunteer": "109", "activity": "815", "label": "daily_activity",
     "tests": [1, 2, 3, 4, 5]},
]


def read_sensor_file(path):
    """Read tab-separated sensor measurements after metadata/header lines."""

    # The first four lines are metadata; line five contains column headers.
    df = pd.read_csv(
        path,
        sep="\t",
        skiprows=4,
        header=0,
        engine="python",
        on_bad_lines="skip",
    )

    # Clean header names, including any trailing empty column.
    df.columns = [
        str(c).strip().lstrip("\ufeff")
        for c in df.columns
    ]
    df = df.loc[:, [c for c in df.columns if c]]

    # Convert sensor fields to numbers; incomplete rows become NaN.
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove entirely empty rows and columns.
    df = df.dropna(axis=1, how="all")
    df = df.dropna(axis=0, how="all")

    # Require usable acceleration values to count a row as a measurement.
    acc_cols = ["Acc_X", "Acc_Y", "Acc_Z"]
    if all(c in df.columns for c in acc_cols):
        df = df.dropna(subset=acc_cols, how="any")

    return df


def add_axis_features(df, prefix, columns, result):
    if not all(c in df.columns for c in columns):
        result[f"{prefix}_axes_found"] = False
        result[f"{prefix}_valid_rows"] = 0
        return

    values = df[columns].replace([np.inf, -np.inf], np.nan).dropna()
    result[f"{prefix}_axes_found"] = True
    result[f"{prefix}_valid_rows"] = int(len(values))

    if values.empty:
        return

    magnitude = np.sqrt((values ** 2).sum(axis=1))

    result[f"{prefix}_magnitude_mean"] = float(magnitude.mean())
    result[f"{prefix}_magnitude_std"] = float(magnitude.std())
    result[f"{prefix}_magnitude_min"] = float(magnitude.min())
    result[f"{prefix}_magnitude_max"] = float(magnitude.max())
    result[f"{prefix}_magnitude_range"] = float(
        magnitude.max() - magnitude.min()
    )
    result[f"{prefix}_magnitude_rms"] = float(
        np.sqrt(np.mean(magnitude ** 2))
    )

    for axis, col in zip(("x", "y", "z"), columns):
        result[f"{prefix}_{axis}_mean"] = float(values[col].mean())
        result[f"{prefix}_{axis}_std"] = float(values[col].std())
        result[f"{prefix}_{axis}_min"] = float(values[col].min())
        result[f"{prefix}_{axis}_max"] = float(values[col].max())


def main():
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_ROOT}")

    results = []
    issues = []

    for recording in RECORDINGS:
        volunteer = recording["volunteer"]
        activity_code = recording["activity"]

        export_folder = DATASET_ROOT / volunteer / "Testler Export"

        if not export_folder.is_dir():
            issues.append({
                "volunteer": volunteer,
                "activity": activity_code,
                "issue": f"Folder not found: {export_folder}",
            })
            continue

        activity_folders = sorted(
            p for p in export_folder.glob(f"{activity_code}-*")
            if p.is_dir()
        )

        if not activity_folders:
            issues.append({
                "volunteer": volunteer,
                "activity": activity_code,
                "issue": "Activity folder not found",
            })
            continue

        activity_folder = activity_folders[0]
        print(f"\nActivity: {activity_folder.name}")

        for test_number in recording["tests"]:
            test_folder = activity_folder / f"Test_{test_number}"

            for sensor_id, sensor_name in SENSORS.items():
                sensor_path = test_folder / f"{sensor_id}.txt"

                if not sensor_path.is_file():
                    issues.append({
                        "volunteer": volunteer,
                        "activity": activity_code,
                        "test": test_number,
                        "sensor": sensor_name,
                        "issue": f"Missing file: {sensor_path}",
                    })
                    continue

                try:
                    df = read_sensor_file(sensor_path)

                    row = {
                        "volunteer": volunteer,
                        "activity_code": activity_code,
                        "activity_folder": activity_folder.name,
                        "true_label": recording["label"],
                        "test": test_number,
                        "sensor_id": sensor_id,
                        "sensor_location": sensor_name,
                        "file_rows": len(df),
                        "file_columns": len(df.columns),
                        "file_path": str(sensor_path),
                    }

                    add_axis_features(
                        df, "acc", ["Acc_X", "Acc_Y", "Acc_Z"], row
                    )
                    add_axis_features(
                        df, "gyr", ["Gyr_X", "Gyr_Y", "Gyr_Z"], row
                    )

                    results.append(row)

                    print(
                        f"  {sensor_name}: {len(df)} valid rows, "
                        f"{len(df.columns)} columns, "
                        f"acc={row['acc_axes_found']}, "
                        f"gyro={row['gyr_axes_found']}"
                    )

                    if len(df) == 0:
                        issues.append({
                            "volunteer": volunteer,
                            "activity": activity_code,
                            "test": test_number,
                            "sensor": sensor_name,
                            "issue": "No valid measurement rows",
                        })

                except Exception as exc:
                    issues.append({
                        "volunteer": volunteer,
                        "activity": activity_code,
                        "test": test_number,
                        "sensor": sensor_name,
                        "issue": str(exc),
                    })
                    print(f"  ERROR {sensor_name}: {exc}")

    if not results:
        raise RuntimeError("No sensor recordings were successfully processed.")

    results_df = pd.DataFrame(results)

    summary_path = OUTPUT_DIR / "problem_sensor_recording_summary.csv"
    issues_path = OUTPUT_DIR / "problem_sensor_missing_files.csv"

    results_df.to_csv(summary_path, index=False)
    pd.DataFrame(issues).to_csv(issues_path, index=False)

    print("\n========== QUALITY CHECK ==========")
    print("Sensor summaries:", len(results_df))
    print("Issues recorded:", len(issues))
    print("Acceleration axes detected:",
          int(results_df["acc_axes_found"].sum()))
    print("Gyroscope axes detected:",
          int(results_df["gyr_axes_found"].sum()))

    print("\n========== SUMMARY BY ACTIVITY ==========")
    metrics = [
        c for c in [
            "acc_magnitude_mean",
            "acc_magnitude_std",
            "acc_magnitude_max",
            "gyr_magnitude_std",
        ]
        if c in results_df.columns
    ]

    print(
        results_df.groupby(["activity_code", "true_label"])[
            ["file_rows", "file_columns"] + metrics
        ].mean().round(4).to_string()
    )

    print("\nSaved:", summary_path)
    print("Saved:", issues_path)
    print("Production model and dashboard were not modified.")


if __name__ == "__main__":
    main()
