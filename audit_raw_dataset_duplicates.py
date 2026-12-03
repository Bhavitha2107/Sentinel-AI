
from pathlib import Path
import hashlib
import json
from collections import defaultdict

DATASET = Path(
    r"C:\Users\bhavi\Downloads\simulated+falls+and+daily+living+activities+data+set\Tests"
)

SENSORS = ["340506", "340527", "340535", "340537", "340539", "340540"]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    # Hash each complete repetition using all six sensor files.
    signatures = defaultdict(list)
    missing = []
    repetitions = 0

    for volunteer_dir in sorted(DATASET.iterdir()):
        if not volunteer_dir.is_dir():
            continue

        volunteer = volunteer_dir.name
        if not volunteer.isdigit():
            continue

        for activity_dir in volunteer_dir.rglob("*"):
            if not activity_dir.is_dir():
                continue
            if not activity_dir.name[:3].isdigit():
                continue

            activity_code = activity_dir.name[:3]

            for test_dir in activity_dir.glob("Test_*"):
                if not test_dir.is_dir():
                    continue

                hashes = []
                for sensor in SENSORS:
                    matches = [
                        p for p in test_dir.rglob("*")
                        if p.is_file() and sensor in p.name
                    ]

                    if not matches:
                        hashes = []
                        missing.append({
                            "volunteer": volunteer,
                            "activity": activity_dir.name,
                            "test": test_dir.name,
                            "sensor": sensor,
                        })
                        break

                    hashes.append(file_hash(matches[0]))

                if len(hashes) != len(SENSORS):
                    continue

                repetitions += 1
                signature = hashlib.sha256(
                    "|".join(hashes).encode("utf-8")
                ).hexdigest()

                signatures[signature].append({
                    "volunteer": volunteer,
                    "activity_code": activity_code,
                    "activity": activity_dir.name,
                    "test": test_dir.name,
                })

    duplicate_groups = [
        records for records in signatures.values()
        if len(records) > 1
    ]

    cross_volunteer_groups = [
        records for records in duplicate_groups
        if len({r["volunteer"] for r in records}) > 1
    ]

    report = {
        "complete_repetitions_checked": repetitions,
        "unique_combined_recordings": len(signatures),
        "duplicate_groups": len(duplicate_groups),
        "cross_volunteer_duplicate_groups": len(cross_volunteer_groups),
        "incomplete_repetitions_or_sensor_files": len(missing),
        "duplicate_groups_detail": duplicate_groups,
        "cross_volunteer_groups_detail": cross_volunteer_groups,
        "missing_sensor_files_detail": missing,
    }

    output = DATASET.parent / "raw_dataset_duplicate_audit.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 60)
    print("RAW DATASET DUPLICATION AUDIT")
    print("=" * 60)
    print("Complete repetitions checked:", repetitions)
    print("Unique combined recordings:", len(signatures))
    print("Duplicate groups:", len(duplicate_groups))
    print("Cross-volunteer duplicate groups:", len(cross_volunteer_groups))
    print("Incomplete repetitions/files:", len(missing))

    print("\nFirst 10 cross-volunteer duplicate groups:")
    for group in cross_volunteer_groups[:10]:
        print(json.dumps(group, indent=2))

    print("\nReport saved to:", output)
    print("No source files or trained models were modified.")


if __name__ == "__main__":
    main()
