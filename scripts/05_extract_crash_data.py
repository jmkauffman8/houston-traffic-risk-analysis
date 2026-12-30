from pathlib import Path
from getpass import getpass
import shutil
import csv
import re

import pandas as pd
import pyzipper


# ============================================================
# 1. Project configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CRASHES = ROOT / "data" / "raw" / "crashes"
AUDITS = ROOT / "data" / "interim" / "audits"

AUDITS.mkdir(parents=True, exist_ok=True)

YEARS = range(2016, 2026)

extraction_records = []
file_records = []
failures = []


# ============================================================
# 2. Secure password input
# ============================================================

password = getpass(
    "Enter your TxDOT extraction password: "
).encode("utf-8")

if not password:
    raise ValueError("Password cannot be empty.")


# ============================================================
# 3. Safe ZIP extraction
# ============================================================

def extract_archive(archive, destination, pwd):

    destination.mkdir(parents=True, exist_ok=True)

    extracted = []

    with pyzipper.AESZipFile(archive) as z:

        z.setpassword(pwd)

        for member in z.infolist():

            target = (
                destination / member.filename
            ).resolve()

            # Prevent archive members from writing
            # outside the intended extraction folder.
            if not target.is_relative_to(
                destination.resolve()
            ):
                raise ValueError(
                    f"Unsafe archive path: {member.filename}"
                )

            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            temp = target.with_name(
                target.name + ".part"
            )

            try:

                with z.open(member) as source:
                    with temp.open("wb") as output:
                        shutil.copyfileobj(source, output)

                if temp.stat().st_size != member.file_size:
                    raise IOError(
                        f"Incorrect extracted size: {target}"
                    )

                temp.replace(target)

                extracted.append(target)

            except Exception:

                temp.unlink(missing_ok=True)
                raise

    return extracted


# ============================================================
# 4. Extract archives with password retry
# ============================================================

def extract_with_retry(archive, destination, pwd):

    try:

        files = extract_archive(
            archive,
            destination,
            pwd,
        )

        return files, pwd

    except RuntimeError as exc:

        if "password" not in str(exc).lower():
            raise

        print(f"\nPassword rejected for {archive.name}")

        new_password = getpass(
            "Enter password for this archive: "
        ).encode("utf-8")

        files = extract_archive(
            archive,
            destination,
            new_password,
        )

        return files, new_password


# ============================================================
# 5. Recursively extract nested archives
# ============================================================

def extract_recursive(
    archive,
    destination,
    pwd,
    year,
    depth=0,
):

    if depth > 5:
        raise RuntimeError(
            "Unexpected archive nesting depth."
        )

    indent = "  " * depth

    print(f"{indent}Extracting: {archive.name}")

    files, used_password = extract_with_retry(
        archive,
        destination,
        pwd,
    )

    extraction_records.append(
        {
            "year": year,
            "archive": archive.name,
            "depth": depth,
            "files_extracted": len(files),
            "status": "success",
        }
    )

    for path in files:

        if path.suffix.lower() == ".zip":

            nested_destination = (
                path.parent / path.stem
            )

            extract_recursive(
                path,
                nested_destination,
                used_password,
                year,
                depth + 1,
            )


# ============================================================
# 6. Process all annual archives
# ============================================================

for year in YEARS:

    print("\n" + "=" * 70)
    print(f"PROCESSING {year}")
    print("=" * 70)

    year_folder = CRASHES / str(year)

    archives = sorted(
        year_folder.glob("*.zip")
    )

    if len(archives) != 1:

        message = (
            f"{year}: Expected one annual archive, "
            f"found {len(archives)}."
        )

        print(message)
        failures.append(message)
        continue

    archive = archives[0]

    destination = year_folder / "extracted"

    try:

        extract_recursive(
            archive,
            destination,
            password,
            year,
        )

        print(f"\n{year} extraction completed!")

    except Exception as exc:

        message = (
            f"{year}: {type(exc).__name__}: {exc}"
        )

        print(f"ERROR: {message}")

        failures.append(message)

        extraction_records.append(
            {
                "year": year,
                "archive": archive.name,
                "status": "failed",
                "error": str(exc),
            }
        )


# ============================================================
# 7. Inventory extracted files
# ============================================================

print("\n" + "=" * 70)
print("EXTRACTED FILE INVENTORY")
print("=" * 70)

for year in YEARS:

    extracted_folder = (
        CRASHES / str(year) / "extracted"
    )

    if not extracted_folder.exists():
        continue

    files = sorted(
        p for p in extracted_folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() != ".part"
    )

    print(f"\n{year}: {len(files)} extracted files")

    for path in files:

        file_records.append(
            {
                "year": year,
                "filename": path.name,
                "extension": path.suffix.lower(),
                "relative_path": str(
                    path.relative_to(ROOT)
                ),
                "size_mb": round(
                    path.stat().st_size / 1024**2,
                    4,
                ),
            }
        )

        print(
            f"  {path.name} "
            f"({path.stat().st_size / 1024**2:.2f} MB)"
        )


inventory = pd.DataFrame(file_records)

inventory.to_csv(
    AUDITS / "crash_file_inventory.csv",
    index=False,
)

pd.DataFrame(extraction_records).to_csv(
    AUDITS / "crash_extraction_manifest.csv",
    index=False,
)


# ============================================================
# 8. Audit CSV and delimited text tables
# ============================================================

print("\n" + "=" * 70)
print("CRASH TABLE AUDIT")
print("=" * 70)

table_records = []

for record in file_records:

    if record["extension"] not in {
        ".csv", ".txt", ".tsv"
    }:
        continue

    path = ROOT / record["relative_path"]

    print(
        f"Auditing {record['year']}: "
        f"{path.name}"
    )

    try:

        # Detect delimiter and encoding.
        encoding = "utf-8-sig"

        try:

            with path.open(
                encoding=encoding
            ) as f:
                sample = f.read(65536)

        except UnicodeDecodeError:

            encoding = "cp1252"

            with path.open(
                encoding=encoding
            ) as f:
                sample = f.read(65536)

        try:

            delimiter = csv.Sniffer().sniff(
                sample,
                delimiters=",|\t;",
            ).delimiter

        except csv.Error:

            delimiter = (
                "\t"
                if path.suffix.lower() == ".tsv"
                else ","
            )

        # Read headers without loading entire tables.
        header = pd.read_csv(
            path,
            sep=delimiter,
            encoding=encoding,
            nrows=0,
        )

        columns = header.columns.tolist()

        # Count parsed records in chunks to limit memory use.
        row_count = 0

        for chunk in pd.read_csv(
            path,
            sep=delimiter,
            encoding=encoding,
            chunksize=100_000,
            dtype=str,
        ):

            row_count += len(chunk)

        table_records.append(
            {
                **record,
                "rows": row_count,
                "columns": len(columns),
                "column_names": " | ".join(columns),
                "delimiter": repr(delimiter),
                "encoding": encoding,
                "status": "success",
            }
        )

        print(
            f"  Rows: {row_count:,} "
            f"| Columns: {len(columns)}"
        )

    except Exception as exc:

        table_records.append(
            {
                **record,
                "status": "failed",
                "error": str(exc),
            }
        )

        failures.append(
            f"Table audit failed: {path.name}: {exc}"
        )

        print(f"  Audit failed: {exc}")


tables = pd.DataFrame(table_records)

tables.to_csv(
    AUDITS / "crash_table_audit.csv",
    index=False,
)


# ============================================================
# 9. Annual extraction summary
# ============================================================

print("\n" + "=" * 70)
print("ANNUAL EXTRACTION SUMMARY")
print("=" * 70)

if not inventory.empty:

    summary = inventory.groupby("year").agg(
        extracted_files=("filename", "count"),
        total_mb=("size_mb", "sum"),
    )

    print(summary.round(2).to_string())

    print("\nFILE TYPES")

    print(
        inventory["extension"]
        .value_counts()
        .to_string()
    )

if not tables.empty:

    successful = tables[
        tables["status"] == "success"
    ]

    if not successful.empty:

        print("\nTABLE RECORD COUNTS")

        print(
            successful[
                [
                    "year",
                    "filename",
                    "rows",
                    "columns",
                ]
            ].to_string(index=False)
        )

        print(
            "\nTotal records across all audited tables: "
            f"{successful['rows'].sum():,.0f}"
        )


# ============================================================
# 10. Final validation
# ============================================================

print("\nAUDIT FILES CREATED")

print(AUDITS / "crash_file_inventory.csv")
print(AUDITS / "crash_extraction_manifest.csv")
print(AUDITS / "crash_table_audit.csv")

if failures:

    print("\nISSUES REQUIRING REVIEW")

    for failure in failures:
        print(f"  - {failure}")

    raise SystemExit(1)

print("\nAll ten annual crash archives extracted successfully!")
print("Crash data extraction and initial audit completed!")
