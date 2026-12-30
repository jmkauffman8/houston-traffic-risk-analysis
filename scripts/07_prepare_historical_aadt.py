from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd


# ============================================================
# 1. Project configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "data/raw/traffic_counts/historical_aadt.csv"
)

BOUNDARIES = (
    ROOT / "data/raw/boundaries/houston_counties.parquet"
)

OUTPUT = ROOT / "data/interim/traffic"
AUDITS = ROOT / "data/interim/audits"

OUTPUT.mkdir(parents=True, exist_ok=True)
AUDITS.mkdir(parents=True, exist_ok=True)

START_YEAR = 2016
END_YEAR = 2025

COUNTIES = [
    "HARRIS",
    "FORT BEND",
    "MONTGOMERY",
    "BRAZORIA",
    "GALVESTON",
    "LIBERTY",
    "WALLER",
    "CHAMBERS",
    "AUSTIN",
]

# Historical field interpretation is provisional
# until confirmed against TxDOT documentation.
HISTORICAL_FIELDS = {
    "AADT_RPT_QTY": 0,
    **{
        f"AADT_RPT_HIST_{i:02d}_QTY": i
        for i in range(1, 10)
    },
}


# ============================================================
# 2. Load statewide traffic data
# ============================================================

df = pd.read_csv(
    INPUT,
    dtype={
        "TRFC_STATN_ID": str,
        "CNTY_NBR": str,
        "DIST_NBR": str,
    },
    low_memory=False,
)

df.columns = df.columns.str.strip().str.upper()

required = {
    "TRFC_STATN_ID",
    "CNTY_NM",
    "CNTY_NBR",
    "AADT_RPT_YEAR",
    "LATEST_AADT_YR",
    "LATEST_AADT_QTY",
    "LATITUDE",
    "LONGITUDE",
    *HISTORICAL_FIELDS.keys(),
}

missing = required - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

print("\nSTATEWIDE TRAFFIC DATA")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns):,}")

df["CNTY_NM"] = (
    df["CNTY_NM"]
    .astype("string")
    .str.upper()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
    .str.replace(r" COUNTY$", "", regex=True)
)

df["TRFC_STATN_ID"] = (
    df["TRFC_STATN_ID"]
    .astype("string")
    .str.strip()
    .replace("", pd.NA)
)

df["CNTY_NBR"] = (
    df["CNTY_NBR"]
    .astype("string")
    .str.strip()
    .replace("", pd.NA)
)

df["AADT_RPT_YEAR"] = pd.to_numeric(
    df["AADT_RPT_YEAR"],
    errors="coerce",
)

if df["AADT_RPT_YEAR"].isna().any():
    raise ValueError("Missing reporting years.")

print("\nReporting years:")
print(
    df["AADT_RPT_YEAR"]
    .value_counts()
    .sort_index()
    .to_string()
)


# ============================================================
# 3. Filter to the Houston study region
# ============================================================

regional = df.loc[
    df["CNTY_NM"].isin(COUNTIES)
].copy()

missing_counties = (
    set(COUNTIES) - set(regional["CNTY_NM"])
)

if missing_counties:
    raise ValueError(
        f"Counties missing from export: {missing_counties}"
    )

print("\nREGIONAL TRAFFIC DATA")
print(f"Rows: {len(regional):,}")
print(
    "Distinct station IDs:",
    regional["TRFC_STATN_ID"].nunique(),
)

print("\nCounty record counts:")
print(
    regional["CNTY_NM"]
    .value_counts()
    .to_string()
)

regional["source_row_id"] = np.arange(
    len(regional)
)

# County-qualified station identifier.
# Retain the original station ID for future joins.
regional["station_key"] = (
    regional["CNTY_NBR"]
    + ":"
    + regional["TRFC_STATN_ID"]
)

missing_station_keys = (
    regional["station_key"].isna().sum()
)

print(
    f"\nMissing station keys: "
    f"{missing_station_keys:,}"
)

regional.to_parquet(
    OUTPUT / "historical_aadt_regional_raw.parquet",
    index=False,
)


# ============================================================
# 4. Validate geographic coordinates
# ============================================================

for col in ["LATITUDE", "LONGITUDE"]:

    regional[col] = pd.to_numeric(
        regional[col],
        errors="coerce",
    )

regional["valid_coordinates"] = (
    regional["LATITUDE"].between(28, 32)
    & regional["LONGITUDE"].between(-98, -93)
)

print("\nCOORDINATE VALIDATION")

print(
    f"Valid regional coordinate pairs: "
    f"{regional['valid_coordinates'].sum():,}"
)

print(
    f"Coordinate coverage: "
    f"{regional['valid_coordinates'].mean():.2%}"
)

valid_geo = regional.loc[
    regional["valid_coordinates"]
].copy()

stations_geo = gpd.GeoDataFrame(
    valid_geo,
    geometry=gpd.points_from_xy(
        valid_geo["LONGITUDE"],
        valid_geo["LATITUDE"],
    ),
    crs="EPSG:4326",
)

counties = gpd.read_parquet(
    BOUNDARIES
).to_crs("EPSG:4326")

region_geometry = counties.geometry.union_all()

stations_geo["inside_study_region"] = (
    stations_geo.geometry.intersects(
        region_geometry
    )
)

print(
    "Stations inside official county boundaries:",
    f"{stations_geo['inside_study_region'].sum():,}",
)

print(
    "Stations outside official county boundaries:",
    f"{(~stations_geo['inside_study_region']).sum():,}",
)

regional["inside_study_region"] = (
    regional["source_row_id"].isin(
        stations_geo.loc[
            stations_geo["inside_study_region"],
            "source_row_id",
        ]
    )
)

stations_geo.to_parquet(
    OUTPUT / "historical_aadt_station_locations.parquet",
    index=False,
)


# ============================================================
# 5. Reshape wide data into station-year observations
# ============================================================

metadata_columns = [
    "source_row_id",
    "station_key",
    "TRFC_STATN_ID",
    "CNTY_NBR",
    "CNTY_NM",
    "DIST_NBR",
    "DIST_NM",
    "CATEGORY",
    "ACTIVE",
    "ON_ROAD",
    "ZLEVEL",
    "COUNT_CYCLE",
    "IN_GRID",
    "LATITUDE",
    "LONGITUDE",
    "valid_coordinates",
    "inside_study_region",
    "AADT_RPT_YEAR",
    "LATEST_AADT_YR",
    "LATEST_AADT_QTY",
]

metadata_columns = [
    c for c in metadata_columns
    if c in regional.columns
]

long = regional.melt(
    id_vars=metadata_columns,
    value_vars=list(HISTORICAL_FIELDS),
    var_name="source_aadt_field",
    value_name="aadt_raw",
)

long["year_offset"] = (
    long["source_aadt_field"]
    .map(HISTORICAL_FIELDS)
)

long["year"] = (
    long["AADT_RPT_YEAR"]
    - long["year_offset"]
).astype(int)

long = long.loc[
    long["year"].between(
        START_YEAR,
        END_YEAR,
    )
].copy()

long["aadt"] = pd.to_numeric(
    long["aadt_raw"],
    errors="coerce",
)

# Provisional plausibility screening.
# Zero and negative values are not usable exposure.
long["valid_aadt"] = (
    long["aadt"].gt(0)
    & long["aadt"].le(1_000_000)
)

long["aadt_status"] = np.select(
    [
        long["aadt_raw"].isna(),
        long["aadt"].isna(),
        long["aadt"].eq(0),
        long["aadt"].lt(0),
        long["aadt"].gt(1_000_000),
    ],
    [
        "missing",
        "nonnumeric",
        "zero",
        "negative",
        "above_plausibility_limit",
    ],
    default="valid",
)

print("\nRESHAPED HISTORICAL DATA")
print(f"Station-year source rows: {len(long):,}")

print("\nAADT value status:")
print(
    long["aadt_status"]
    .value_counts()
    .to_string()
)


# ============================================================
# 6. Validate historical year interpretation
# ============================================================

long["latest_year_numeric"] = pd.to_numeric(
    long["LATEST_AADT_YR"],
    errors="coerce",
)

long["latest_aadt_numeric"] = pd.to_numeric(
    long["LATEST_AADT_QTY"],
    errors="coerce",
)

latest_comparison = long.loc[
    long["year"].eq(long["latest_year_numeric"])
    & long["valid_aadt"]
    & long["latest_aadt_numeric"].gt(0)
].copy()

latest_comparison["quantity_matches"] = np.isclose(
    latest_comparison["aadt"],
    latest_comparison["latest_aadt_numeric"],
    rtol=0,
    atol=0,
)

latest_comparison["quantity_difference"] = (
    latest_comparison["aadt"]
    - latest_comparison["latest_aadt_numeric"]
)

print("\nHISTORICAL YEAR MAPPING CHECK")
print(
    f"Comparable latest-year observations: "
    f"{len(latest_comparison):,}"
)

if not latest_comparison.empty:

    match_rate = (
        latest_comparison["quantity_matches"]
        .mean()
    )

    print(
        f"Exact AADT quantity agreement: "
        f"{match_rate:.2%}"
    )

    if match_rate < 0.95:

        print(
            "WARNING: Historical field interpretation "
            "requires further investigation."
        )

else:

    print(
        "WARNING: No latest-year comparisons available."
    )

latest_comparison.to_csv(
    AUDITS / "historical_aadt_year_mapping_audit.csv",
    index=False,
)


# ============================================================
# 7. Audit annual data availability
# ============================================================

annual_records = []

for year, group in long.groupby("year"):

    valid = group.loc[group["valid_aadt"]]

    annual_records.append(
        {
            "year": year,
            "source_rows": len(group),
            "valid_aadt_rows": len(valid),
            "missing_or_invalid": (
                len(group) - len(valid)
            ),
            "valid_pct": round(
                100 * group["valid_aadt"].mean(),
                2,
            ),
            "unique_stations": (
                valid["station_key"].nunique()
            ),
            "median_aadt": valid["aadt"].median(),
            "mean_aadt": valid["aadt"].mean(),
            "max_aadt": valid["aadt"].max(),
        }
    )

annual = pd.DataFrame(annual_records)

print("\nANNUAL AADT AVAILABILITY")
print(annual.round(2).to_string(index=False))

annual.to_csv(
    AUDITS / "historical_aadt_annual_coverage.csv",
    index=False,
)


# ============================================================
# 8. Identify duplicate station-year observations
# ============================================================

observed = long.loc[
    long["valid_aadt"]
    & long["station_key"].notna()
].copy()

key = ["station_key", "year"]

duplicate_mask = observed.duplicated(
    subset=key,
    keep=False,
)

duplicates = observed.loc[
    duplicate_mask
].sort_values(key)

print("\nSTATION-YEAR DUPLICATE AUDIT")
print(
    f"Rows involved in duplicate keys: "
    f"{len(duplicates):,}"
)

duplicates.to_csv(
    AUDITS / "historical_aadt_duplicate_keys.csv",
    index=False,
)

# Identify duplicate keys with conflicting volumes.
key_summary = (
    observed.groupby(key)
    .agg(
        records=("aadt", "size"),
        distinct_aadt=("aadt", "nunique"),
    )
    .reset_index()
)

conflicting_keys = key_summary.loc[
    key_summary["distinct_aadt"].gt(1),
    key,
]

conflicts = observed.merge(
    conflicting_keys,
    on=key,
    how="inner",
)

print(
    f"Conflicting station-year keys: "
    f"{len(conflicting_keys):,}"
)

conflicts.to_csv(
    AUDITS / "historical_aadt_conflicting_values.csv",
    index=False,
)

# Quarantine every repeated station-year key.
# Equal AADT values do not prove the records refer
# to the same physical station or roadbed.
clean = observed.loc[
    ~duplicate_mask
].copy()

assert not clean.duplicated(key).any()

print(
    f"Unambiguous observed station-years: "
    f"{len(clean):,}"
)


# ============================================================
# 9. County-year coverage
# ============================================================

county_year = (
    clean.groupby(["CNTY_NM", "year"])
    .agg(
        stations=("station_key", "nunique"),
        median_aadt=("aadt", "median"),
        mean_aadt=("aadt", "mean"),
    )
    .reset_index()
)

print("\nVALID STATIONS BY COUNTY AND YEAR")

print(
    county_year.pivot(
        index="CNTY_NM",
        columns="year",
        values="stations",
    ).fillna(0).astype(int).to_string()
)

county_year.to_csv(
    AUDITS / "historical_aadt_county_year_coverage.csv",
    index=False,
)


# ============================================================
# 10. Station continuity across years
# ============================================================

continuity = (
    clean.groupby("station_key")
    .agg(
        years_available=("year", "nunique"),
        first_year=("year", "min"),
        last_year=("year", "max"),
        median_aadt=("aadt", "median"),
    )
    .reset_index()
)

print("\nSTATION CONTINUITY")

print(
    continuity["years_available"]
    .value_counts()
    .sort_index()
    .to_string()
)

complete_stations = continuity.loc[
    continuity["years_available"].eq(10)
]

print(
    f"\nStations with all ten years: "
    f"{len(complete_stations):,}"
)

continuity.to_csv(
    AUDITS / "historical_aadt_station_continuity.csv",
    index=False,
)


# ============================================================
# 11. Annual changes at consistently identified stations
# ============================================================

changes = clean[
    ["station_key", "year", "aadt"]
].sort_values(
    ["station_key", "year"]
).copy()

changes["previous_year"] = (
    changes.groupby("station_key")["year"]
    .shift()
)

changes["previous_aadt"] = (
    changes.groupby("station_key")["aadt"]
    .shift()
)

changes = changes.loc[
    changes["year"].sub(
        changes["previous_year"]
    ).eq(1)
].copy()

changes["pct_change"] = (
    changes["aadt"]
    / changes["previous_aadt"]
    - 1
) * 100

change_summary = (
    changes.groupby("year")
    .agg(
        matched_stations=("station_key", "size"),
        median_pct_change=("pct_change", "median"),
        mean_pct_change=("pct_change", "mean"),
    )
)

print("\nMATCHED STATION YEAR-OVER-YEAR CHANGES")
print(change_summary.round(2).to_string())

change_summary.to_csv(
    AUDITS / "historical_aadt_annual_changes.csv"
)


# ============================================================
# 12. Export analytical datasets
# ============================================================

# Retain the full panel, including missing values.
long.to_parquet(
    OUTPUT / "historical_aadt_station_year_all.parquet",
    index=False,
)

# Unambiguous, positive observed AADT values.
clean["aadt"] = clean["aadt"].astype(float)

clean.to_parquet(
    OUTPUT / "historical_aadt_station_year_observed.parquet",
    index=False,
)

# Spatial subset for future road network integration.
spatial = clean.loc[
    clean["valid_coordinates"]
    & clean["inside_study_region"]
].copy()

spatial = gpd.GeoDataFrame(
    spatial,
    geometry=gpd.points_from_xy(
        spatial["LONGITUDE"],
        spatial["LATITUDE"],
    ),
    crs="EPSG:4326",
)

spatial.to_parquet(
    OUTPUT / "historical_aadt_station_year_geo.parquet",
    index=False,
)


# ============================================================
# 13. Final validation
# ============================================================

assert clean["year"].between(
    START_YEAR,
    END_YEAR,
).all()

assert clean["aadt"].gt(0).all()
assert not clean.duplicated(key).any()
assert spatial.geometry.notna().all()

print("\n" + "=" * 70)
print("FINAL HISTORICAL AADT SUMMARY")
print("=" * 70)

print(f"Statewide source rows: {len(df):,}")
print(f"Regional source rows: {len(regional):,}")

print(
    f"Regional unique station keys: "
    f"{regional['station_key'].nunique():,}"
)

print(
    f"Full station-year source rows: "
    f"{len(long):,}"
)

print(
    f"Unambiguous observed station-years: "
    f"{len(clean):,}"
)

print(
    f"Spatially usable station-years: "
    f"{len(spatial):,}"
)

print(
    f"Stations with ten complete years: "
    f"{len(complete_stations):,}"
)

print(
    f"Conflicting station-year keys: "
    f"{len(conflicting_keys):,}"
)

print("\nOUTPUT FILES")

for path in sorted(OUTPUT.glob("*.parquet")):

    print(
        f"{path.name}: "
        f"{path.stat().st_size / 1024**2:.2f} MB"
    )

print(
    "\nNOTE: Historical year mapping and station "
    "identity remain subject to source verification."
)

print("\nHistorical AADT preparation completed!")
