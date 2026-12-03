
from pathlib import Path
import hashlib

DATASET = Path(
    r"C:\Users\bhavi\Downloads\simulated+falls+and+daily+living+activities+data+set\Tests"
)

SENSORS = ["340506", "340527", "340535", "340537", "340539", "340540"]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_activity_folder(volunteer):
    volunteer_dir = DATASET / volunteer

    if not volunteer_dir.exists():
        return None

    matches = list(volunteer_dir.rglob("903-*"))
    matches = [p for p in matches if p.is_dir()]
    return matches[0] if matches else None


def find_sensor_file(activity_folder, repetition, sensor):
    repetition_folder = activity_folder / f"Test_{repetition}"

    if not repetition_folder.exists():
        return None

    matches = [
        p for p in repetition_folder.rglob("*")
        if p.is_file() and sensor in p.name
    ]
    return matches[0] if matches else None


print("=" * 65)
print("RAW SENSOR COMPARISON — ACTIVITY 903")
print("=" * 65)

folders = {
    volunteer: find_activity_folder(volunteer)
    for volunteer in ["204", "205"]
}

for volunteer, folder in folders.items():
    print(f"Volunteer {volunteer}: {folder}")

if any(folder is None for folder in folders.values()):
    print("\nCould not locate the activity folder. Check the paths above.")
    raise SystemExit(1)

for repetition in range(1, 6):
    print(f"\n--- Test_{repetition} ---")

    for sensor in SENSORS:
        file_a = find_sensor_file(folders["204"], repetition, sensor)
        file_b = find_sensor_file(folders["205"], repetition, sensor)

        if file_a is None or file_b is None:
            print(f"{sensor}: FILE MISSING")
            continue

        identical = sha256(file_a) == sha256(file_b)
        result = "IDENTICAL" if identical else "DIFFERENT"
        print(f"{sensor}: {result}")

print("\nComparison complete. No dataset or model files were modified.")
