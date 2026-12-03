
from pathlib import Path
from collections import Counter

DATASET_ROOT = Path(
    r"C:\Users\bhavi\Downloads\simulated+falls+and+daily+living+activities+data+set\Tests"
)

ACTIVITY_CODES = {
    "fall": set(range(901, 921)),
    "daily": set(range(801, 817)),
}

def main():
    volunteer_folders = sorted(
        [p for p in DATASET_ROOT.iterdir() if p.is_dir()],
        key=lambda p: p.name
    )

    print(f"Dataset directory: {DATASET_ROOT}")
    print(f"Volunteer folders found: {len(volunteer_folders)}")

    activity_counts = Counter()
    text_file_count = 0
    test_folder_count = 0
    missing_exports = []

    for volunteer in volunteer_folders:
        export_dirs = list(volunteer.rglob("Testler Export"))

        if not export_dirs:
            missing_exports.append(volunteer.name)
            continue

        for export_dir in export_dirs:
            for activity_dir in export_dir.iterdir():
                if not activity_dir.is_dir():
                    continue

                code = activity_dir.name.split("-", 1)[0]
                if not code.isdigit():
                    continue

                code = int(code)
                if code in ACTIVITY_CODES["fall"]:
                    activity_counts["fall activity folders"] += 1
                elif code in ACTIVITY_CODES["daily"]:
                    activity_counts["daily activity folders"] += 1
                else:
                    activity_counts["other activity folders"] += 1

                for test_dir in activity_dir.iterdir():
                    if test_dir.is_dir() and test_dir.name.startswith("Test_"):
                        test_folder_count += 1
                        text_file_count += sum(
                            1 for f in test_dir.iterdir()
                            if f.is_file() and f.suffix.lower() in {".txt", ""}
                        )

    print("\n========== DATASET INSPECTION ==========")
    print(f"Volunteer folders: {len(volunteer_folders)}")
    print(f"Test repetition folders: {test_folder_count}")
    print(f"Potential sensor text files: {text_file_count}")

    for name, count in sorted(activity_counts.items()):
        print(f"{name}: {count}")

    if missing_exports:
        print("\nFolders without a Testler Export directory:")
        print(", ".join(missing_exports))

    print("\nInspection only — no dataset files were modified.")

if __name__ == "__main__":
    main()
