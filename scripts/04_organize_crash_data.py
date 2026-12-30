from pathlib import Path
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CRASHES = ROOT / "data" / "raw" / "crashes"

CRASHES.mkdir(parents=True, exist_ok=True)

YEARS = range(2016, 2026)

# Create annual folders.
for year in YEARS:
    (CRASHES / str(year)).mkdir(exist_ok=True)

# Identify and organize the original annual archives.
for path in sorted(CRASHES.glob("*.zip")):

    match = re.search(
        r"_(\d{8})-(\d{8})_",
        path.name
    )

    if not match:
        print(f"Unrecognized filename: {path.name}")
        continue

    start_date, end_date = match.groups()

    year = int(start_date[:4])

    if year not in YEARS:
        print(f"Unexpected year: {year}")
        continue

    destination = CRASHES / str(year) / path.name

    if destination.exists():
        print(f"Already exists: {destination.name}")
        continue

    shutil.move(str(path), str(destination))

    print(f"Organized {year}: {destination.name}")

# Validate annual archive availability.
print("\nANNUAL CRASH DATA INVENTORY")
print("=" * 60)

for year in YEARS:

    archives = sorted(
        (CRASHES / str(year)).glob("*.zip")
    )

    total_mb = sum(
        p.stat().st_size for p in archives
    ) / 1024**2

    print(
        f"{year}: {len(archives)} archive(s), "
        f"{total_mb:.2f} MB"
    )

    for archive in archives:

        with zipfile.ZipFile(archive) as z:

            for member in z.infolist():

                encrypted = bool(member.flag_bits & 0x1)

                print(
                    f"  {member.filename} "
                    f"| Encrypted: {encrypted}"
                )

missing = [
    year for year in YEARS
    if not list(
        (CRASHES / str(year)).glob("*.zip")
    )
]

if missing:
    print(f"\nMissing years: {missing}")
else:
    print("\nAll ten annual crash archives are present!")

print("\nCrash archive organization completed!")
