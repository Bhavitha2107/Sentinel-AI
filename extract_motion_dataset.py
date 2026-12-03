
from pathlib import Path
import subprocess
import sys

# Dataset locations
DATASET_ROOT = Path(
    r"C:\Users\bhavi\Downloads\simulated+falls+and+daily+living+activities+data+set"
)
ARCHIVES_FOLDER = DATASET_ROOT / "Tests"
SEVEN_ZIP = Path(r"C:\Program Files\7-Zip\7z.exe")

def main():
    if not SEVEN_ZIP.is_file():
        print(f"ERROR: 7-Zip was not found at: {SEVEN_ZIP}")
        print("Check the installation path before continuing.")
        sys.exit(1)

    if not ARCHIVES_FOLDER.is_dir():
        print(f"ERROR: Archive folder not found: {ARCHIVES_FOLDER}")
        sys.exit(1)

    archives = sorted(
        ARCHIVES_FOLDER.glob("*.rar"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem
    )

    if not archives:
        print("No volunteer .rar archives found.")
        print(f"Checked: {ARCHIVES_FOLDER}")
        return

    print(f"Found {len(archives)} volunteer archives.")
    print("Existing extracted folders will be skipped.\n")

    succeeded = []
    failed = []
    skipped = []

    for archive in archives:
        volunteer_folder = ARCHIVES_FOLDER / archive.stem

        # Keep the already extracted volunteer folder intact.
        if volunteer_folder.is_dir():
            print(f"SKIP: {archive.name} — folder already exists")
            skipped.append(archive.name)
            continue

        print(f"\nExtracting {archive.name} ...")

        result = subprocess.run(
            [
                str(SEVEN_ZIP),
                "x",
                "-y",
                f"-o{ARCHIVES_FOLDER}",
                str(archive),
            ],
            capture_output=True,
            text=True,
            errors="replace",
        )

        if result.returncode == 0 and volunteer_folder.is_dir():
            print(f"SUCCESS: {archive.name}")
            succeeded.append(archive.name)
        else:
            print(f"FAILED: {archive.name}")
            if result.stderr.strip():
                print(result.stderr.strip()[-1000:])
            if result.stdout.strip():
                print(result.stdout.strip()[-1000:])
            failed.append(archive.name)

    print("\n========== EXTRACTION SUMMARY ==========")
    print(f"Extracted successfully: {len(succeeded)}")
    print(f"Skipped existing folders: {len(skipped)}")
    print(f"Failed: {len(failed)}")

    if failed:
        print("\nArchives needing attention:")
        for name in failed:
            print(f" - {name}")

    print("\nOriginal .rar archives have not been deleted.")

if __name__ == "__main__":
    main()
