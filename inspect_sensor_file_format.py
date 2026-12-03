
from pathlib import Path

ROOT = Path(
    r"C:\Users\bhavi\Downloads\simulated+falls+and+daily+living+activities+data+set\Tests"
)

FILES_TO_INSPECT = [
    ("206", "903", "Test_1", "340506"),
    ("206", "903", "Test_1", "340535"),
    ("109", "815", "Test_1", "340506"),
    ("109", "815", "Test_1", "340537"),
]

for volunteer, activity_code, test_name, sensor_id in FILES_TO_INSPECT:
    print("\n" + "=" * 80)

    export_folder = ROOT / volunteer / "Testler Export"

    if not export_folder.is_dir():
        print("Export folder not found:", export_folder)
        continue

    activities = sorted(
        p for p in export_folder.glob(f"{activity_code}-*")
        if p.is_dir()
    )

    if not activities:
        print("Activity folder not found:", activity_code)
        continue

    test_folder = activities[0] / test_name
    file_path = test_folder / f"{sensor_id}.txt"

    print("VOLUNTEER:", volunteer)
    print("ACTIVITY:", activities[0].name)
    print("FILE:", file_path)
    print("EXISTS:", file_path.is_file())

    if not file_path.is_file():
        print("Sensor file not found.")
        continue

    raw = file_path.read_bytes()
    content = raw.decode("utf-8-sig", errors="replace")
    lines = content.splitlines()

    print("FILE SIZE:", len(raw), "bytes")
    print("TOTAL LINES:", len(lines))
    print("\nFIRST 20 NON-EMPTY LINES:")

    shown = 0
    for number, line in enumerate(lines, start=1):
        if line.strip():
            print(f"{number}: {line[:300]!r}")
            shown += 1
            if shown >= 20:
                break

    print("\nRAW FILE END PREVIEW:")
    print(repr(content[-500:]))

print("\nDiagnostic complete.")
