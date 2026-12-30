from pathlib import Path
import re

import pandas as pd
import numpy as np


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CRASHES = ROOT / "data" / "raw" / "crashes"
AUDITS = ROOT / "data" / "interim" / "audits"

AUDITS.mkdir(parents=True, exist_ok=True)

YEARS = range(2016, 2026)

FIELDS = [
    "Crash_ID",
    "Crash_Date",
    "Crash_Time",
    "Cnty_ID",
    "Rpt_CRIS_Cnty_ID",
    "Latitude",
    "Longitude",
    "Rpt_Latitude",
    "Rpt_Longitude",
    "Crash_Speed_Limit",
    "Nbr_Of_Lane",
    "Roadbed_Width",
    "Func_Sys_ID",
    "Surf_Type_ID",
    "Surf_Cond_ID",
    "Median_Type_ID",
    "Median_Width",
    "Shldr_Width_Left",
    "Shldr_Width_Right",
    "Road_Algn_ID",
    "Curve_Type_ID",
    "Adt_Curnt_Amt",
    "Adt_Curnt_Year",
    "Adt_Adj_Curnt_Amt",
    "Trk_Aadt_Pct",
    "Road_Constr_Zone_Fl",
    "At_Intrsct_Fl",
    "Traffic_Cntl_ID",
    "FHE_Collsn_ID",
    "Harm_Evnt_ID",
    "Crash_Sev_ID",
    "Death_Cnt",
    "Tot_Injry_Cnt",
    "Sus_Serious_Injry_Cnt",
    "Onsys_Fl",
    "Located_Fl",
    "Hwy_Sys",
    "Hwy_Nbr",
    "Dfo",
    "Control",
    "Section",
    "Milepoint",
]


# ============================================================
# 2. Locate crash-level tables
# ============================================================

files = sorted(
    p for p in CRASHES.rglob("*.csv")
    if re.search(r"_crash_\d{8}-\d{8}_", p.name)
)

print(f"Crash tables found: {len(files)}")

assert len(files) == 21, (
    f"Expected 21 crash tables, found {len(files)}"
)


# ============================================================
# 3. Load selected crash-level columns
# ============================================================

frames = []

for path in files:

    year = int(path.relative_to(CRASHES).parts[0])

    print(f"Loading {year}: {path.name}")

    df = pd.read_csv(
        path,
        usecols=lambda c: c in FIELDS,
        dtype=str,
        low_memory=False,
    )

    df["source_year"] = year
    df["source_file"] = path.name

    frames.append(df)

crashes = pd.concat(
    frames,
    ignore_index=True,
    sort=False,
)

del frames

print("\nCOMBINED RAW CRASH DATA")
print(f"Rows: {len(crashes):,}")
print(f"Columns: {len(crashes.columns):,}")


# ============================================================
# 4. Validate crash identifiers
# ============================================================

crashes["Crash_ID"] = (
    crashes["Crash_ID"]
    .str.strip()
    .replace("", pd.NA)
)

missing_ids = crashes["Crash_ID"].isna().sum()

duplicate_mask = (
    crashes["Crash_ID"].notna()
    & crashes["Crash_ID"].duplicated(keep=False)
)

duplicate_rows = crashes.loc[
    duplicate_mask,
    [
        "Crash_ID",
        "Crash_Date",
        "source_year",
        "source_file",
    ],
].sort_values("Crash_ID")

print("\nCRASH ID VALIDATION")
print(f"Missing crash IDs: {missing_ids:,}")
print(
    f"Unique crash IDs: "
    f"{crashes['Crash_ID'].nunique():,}"
)
print(
    f"Rows involved in duplicate IDs: "
    f"{len(duplicate_rows):,}"
)
print(
    f"Distinct duplicated IDs: "
    f"{duplicate_rows['Crash_ID'].nunique():,}"
)

duplicate_rows.to_csv(
    AUDITS / "crash_duplicate_ids.csv",
    index=False,
)

if not duplicate_rows.empty:

    print("\nDUPLICATES BY SOURCE YEAR")

    print(
        duplicate_rows.groupby("source_year")
        .agg(
            duplicate_rows=("Crash_ID", "size"),
            duplicated_ids=("Crash_ID", "nunique"),
        )
        .to_string()
    )


# ============================================================
# 5. Validate dates
# ============================================================

crashes["parsed_date"] = pd.to_datetime(
    crashes["Crash_Date"],
    format="mixed",
    errors="coerce",
)

crashes["actual_year"] = (
    crashes["parsed_date"].dt.year
)

print("\nDATE VALIDATION")
print(
    "Invalid or missing dates:",
    crashes["parsed_date"].isna().sum(),
)
print(
    "Earliest crash:",
    crashes["parsed_date"].min(),
)
print(
    "Latest crash:",
    crashes["parsed_date"].max(),
)

year_mismatch = (
    crashes["actual_year"].notna()
    & crashes["actual_year"].ne(
        crashes["source_year"]
    )
)

print(
    "Source year mismatches:",
    year_mismatch.sum(),
)

expected_days = pd.date_range(
    "2016-01-01",
    "2025-12-31",
    freq="D",
)

observed_days = pd.DatetimeIndex(
    crashes["parsed_date"]
    .dropna()
    .dt.normalize()
    .unique()
)

missing_days = expected_days.difference(
    observed_days
)

print(f"Missing calendar days: {len(missing_days)}")

if len(missing_days):
    print(missing_days.tolist())

annual = crashes.groupby("source_year").agg(
    raw_rows=("Crash_ID", "size"),
    unique_crashes=("Crash_ID", "nunique"),
    first_date=("parsed_date", "min"),
    last_date=("parsed_date", "max"),
    observed_days=("parsed_date", "nunique"),
)

print("\nANNUAL CRASH COUNTS")
print(annual.to_string())

annual.to_csv(
    AUDITS / "crash_annual_validation.csv"
)


# ============================================================
# 6. Investigate the 2023 schema transition
# ============================================================

transition = crashes.loc[
    crashes["source_year"] == 2023
]

print("\n2023 SOURCE FILE VALIDATION")

print(
    transition.groupby("source_file")
    .agg(
        rows=("Crash_ID", "size"),
        unique_ids=("Crash_ID", "nunique"),
        first_date=("parsed_date", "min"),
        last_date=("parsed_date", "max"),
    )
    .to_string()
)

groups = {
    name: set(group["Crash_ID"].dropna())
    for name, group in transition.groupby(
        "source_file"
    )
}

print("\n2023 PAIRWISE CRASH ID OVERLAP")

names = list(groups)

for i, name_a in enumerate(names):

    for name_b in names[i + 1:]:

        overlap = (
            groups[name_a] & groups[name_b]
        )

        print(f"\n{name_a}")
        print(f"{name_b}")
        print(f"Shared crash IDs: {len(overlap):,}")


# ============================================================
# 7. Validate geographic coordinates
# ============================================================

coordinate_pairs = [
    ("Latitude", "Longitude"),
    ("Rpt_Latitude", "Rpt_Longitude"),
]

for lat_col, lon_col in coordinate_pairs:

    lat = pd.to_numeric(
        crashes[lat_col],
        errors="coerce",
    )

    lon = pd.to_numeric(
        crashes[lon_col],
        errors="coerce",
    )

    # Broad regional plausibility check.
    # Exact county containment comes later.
    valid = (
        lat.between(28, 32)
        & lon.between(-98, -93)
    )

    crashes[f"valid_{lat_col}"] = valid

    print(f"\nCOORDINATES: {lat_col}, {lon_col}")

    print(f"Valid regional pairs: {valid.sum():,}")
    print(f"Coverage: {100 * valid.mean():.2f}%")

    print(
        crashes.groupby("source_year")[
            f"valid_{lat_col}"
        ].mean().mul(100).round(2).to_string()
    )


# ============================================================
# 8. Audit analytical field completeness
# ============================================================

records = []

for year, group in crashes.groupby("source_year"):

    for field in FIELDS:

        if field not in group.columns:
            continue

        series = group[field]

        missing = (
            series.isna()
            | series.fillna("").str.strip().eq("")
        )

        records.append(
            {
                "year": year,
                "field": field,
                "rows": len(group),
                "nonmissing": int((~missing).sum()),
                "missing_pct": round(
                    100 * missing.mean(), 2
                ),
                "unique_values": (
                    series.nunique()
                ),
            }
        )

completeness = pd.DataFrame(records)

completeness.to_csv(
    AUDITS / "crash_field_completeness.csv",
    index=False,
)

print("\nFIELD MISSINGNESS BY YEAR (%)")

print(
    completeness.pivot(
        index="field",
        columns="year",
        values="missing_pct",
    ).to_string()
)


# ============================================================
# 9. Validate numeric roadway attributes
# ============================================================

# These are provisional plausibility ranges,
# not final TxDOT data dictionary rules.
ranges = {
    "Crash_Speed_Limit": (5, 85),
    "Nbr_Of_Lane": (1, 30),
    "Adt_Curnt_Amt": (1, 1_000_000),
    "Trk_Aadt_Pct": (0, 100),
}

numeric_records = []

for field, (lower, upper) in ranges.items():

    values = pd.to_numeric(
        crashes[field],
        errors="coerce",
    )

    valid = values.between(lower, upper)

    numeric_records.append(
        {
            "field": field,
            "numeric_values": int(
                values.notna().sum()
            ),
            "plausible_values": int(valid.sum()),
            "plausible_pct": round(
                100 * valid.mean(), 2
            ),
            "zero_values": int(
                values.eq(0).sum()
            ),
            "median_valid": values[valid].median(),
            "min_valid": values[valid].min(),
            "max_valid": values[valid].max(),
        }
    )

numeric_audit = pd.DataFrame(numeric_records)

print("\nNUMERIC ROADWAY ATTRIBUTE AUDIT")
print(numeric_audit.to_string(index=False))

numeric_audit.to_csv(
    AUDITS / "crash_numeric_roadway_audit.csv",
    index=False,
)


# ============================================================
# 10. Check AADT reference years
# ============================================================

aadt_year = pd.to_numeric(
    crashes["Adt_Curnt_Year"],
    errors="coerce",
)

aadt = pd.to_numeric(
    crashes["Adt_Curnt_Amt"],
    errors="coerce",
)

valid_aadt = (
    aadt.gt(0)
    & aadt_year.between(1900, 2026)
    & crashes["actual_year"].notna()
)

comparison = crashes.loc[
    valid_aadt,
    ["source_year", "actual_year"],
].copy()

comparison["aadt_year"] = aadt_year[valid_aadt]

comparison["year_difference"] = (
    comparison["aadt_year"]
    - comparison["actual_year"]
)

print("\nAADT REFERENCE YEAR VALIDATION")

print(
    f"Crashes with usable AADT and reference year: "
    f"{len(comparison):,}"
)

print(
    f"AADT year equals crash year: "
    f"{comparison['year_difference'].eq(0).sum():,}"
)

print(
    f"AADT year precedes crash year: "
    f"{comparison['year_difference'].lt(0).sum():,}"
)

print(
    f"AADT year follows crash year: "
    f"{comparison['year_difference'].gt(0).sum():,}"
)

print("\nAADT YEAR DIFFERENCE DISTRIBUTION")

print(
    comparison["year_difference"]
    .value_counts()
    .sort_index()
    .to_string()
)

aadt_audit = (
    comparison.groupby(
        ["source_year", "aadt_year"]
    )
    .size()
    .reset_index(name="crash_count")
)

aadt_audit.to_csv(
    AUDITS / "crash_aadt_year_audit.csv",
    index=False,
)


# ============================================================
# 11. Final summary
# ============================================================

print("\n" + "=" * 70)
print("FINAL CRASH VALIDATION SUMMARY")
print("=" * 70)

print(f"Raw crash rows: {len(crashes):,}")
print(
    f"Unique crash IDs: "
    f"{crashes['Crash_ID'].nunique():,}"
)
print(f"Missing IDs: {missing_ids:,}")
print(f"Missing calendar days: {len(missing_days)}")

print(
    "Valid official coordinate pairs: "
    f"{crashes['valid_Latitude'].mean():.2%}"
)

print(
    "Valid reported coordinate pairs: "
    f"{crashes['valid_Rpt_Latitude'].mean():.2%}"
)

print("\nAudit files saved to:")
print(AUDITS)

print("\nCrash record validation completed!")
