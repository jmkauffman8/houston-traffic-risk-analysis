from pathlib import Path
import json

import pandas as pd
import geopandas as gpd


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data/raw"
AUDITS = ROOT / "data/interim/audits"

ROAD_NETWORK = RAW / "road_network"
TRAFFIC = RAW / "traffic_counts"
WEATHER = RAW / "weather"

AUDITS.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Historical roadway inventory summary
# ============================================================

print("\n" + "=" * 80)
print("HISTORICAL ROADWAY INVENTORY")
print("=" * 80)

manifest = pd.read_csv(
    AUDITS / "roadway_inventory_download_manifest.csv"
)

display_columns = [
    "year",
    "status",
    "feature_count",
    "column_count",
    "missing_geometry",
    "invalid_geometry",
    "size_mb",
]

display_columns = [
    c for c in display_columns
    if c in manifest.columns
]

print(
    manifest[display_columns]
    .to_string(index=False)
)


# ============================================================
# 3. Compare historical roadway schemas
# ============================================================

print("\n" + "=" * 80)
print("HISTORICAL ROADWAY SCHEMA")
print("=" * 80)

fields = pd.read_csv(
    AUDITS / "roadway_inventory_historical_fields.csv"
)

fields["normalized_field"] = (
    fields["field_name"]
    .str.upper()
    .str.strip()
)

schema = pd.crosstab(
    fields["normalized_field"],
    fields["year"],
).gt(0)

schema["years_present"] = schema.sum(axis=1)

n_years = fields["year"].nunique()

common = schema.loc[
    schema["years_present"].eq(n_years)
]

partial = schema.loc[
    schema["years_present"].lt(n_years)
]

print(f"Inventory years: {n_years}")
print(f"Distinct field names: {len(schema)}")
print(f"Fields present in every year: {len(common)}")
print(f"Fields with changing availability: {len(partial)}")

print("\nCOMMON FIELD DEFINITIONS")

common_fields = fields.loc[
    fields["normalized_field"].isin(common.index)
][
    ["normalized_field", "field_alias", "field_type"]
].drop_duplicates()

print(common_fields.to_string(index=False))

print("\nFIELDS WITH CHANGING AVAILABILITY")
print(partial.to_string())

common_fields.to_csv(
    AUDITS / "roadway_inventory_common_fields.csv",
    index=False,
)


# ============================================================
# 4. Identify analytically important roadway attributes
# ============================================================

print("\n" + "=" * 80)
print("ROADWAY ATTRIBUTE AVAILABILITY")
print("=" * 80)

patterns = {
    "speed_limit": r"speed|spd",
    "lanes": r"lane|nbr_ln|num_ln",
    "functional_class": r"func|f_system",
    "roadbed": r"roadbed|rdbd",
    "median": r"median|medn",
    "shoulder": r"shoulder|shldr",
    "access_control": r"access|accs",
    "surface": r"surface|surf",
    "urban_rural": r"urban|rural",
    "traffic_volume": r"aadt|adt",
    "truck_traffic": r"truck|trck",
    "route_identifier": r"route|rte|gid",
    "linear_reference": r"dfo|milepoint",
    "roadway_length": r"length|mile|lth",
    "reference_year": r"year|date",
}

search_text = (
    fields["field_name"].fillna("")
    + " "
    + fields["field_alias"].fillna("")
)

attribute_records = []

for attribute, pattern in patterns.items():

    matched = fields.loc[
        search_text.str.contains(
            pattern,
            case=False,
            regex=True,
        )
    ]

    print(f"\n{attribute.upper()}")

    if matched.empty:

        print("No matching field names.")
        continue

    summary = (
        matched.groupby(
            ["normalized_field", "field_alias"],
            dropna=False,
        )
        .agg(
            years_present=("year", "nunique"),
            first_year=("year", "min"),
            last_year=("year", "max"),
        )
        .reset_index()
    )

    print(summary.to_string(index=False))

    summary["attribute"] = attribute

    attribute_records.append(summary)

if attribute_records:

    pd.concat(
        attribute_records,
        ignore_index=True,
    ).to_csv(
        AUDITS / "roadway_attribute_candidates.csv",
        index=False,
    )


# ============================================================
# 5. Check potential 2025 roadway inventory
# ============================================================

print("\n" + "=" * 80)
print("2025 ROADWAY INVENTORY CANDIDATES")
print("=" * 80)

candidate_path = (
    ROAD_NETWORK
    / "roadway_inventory_2025_candidates.json"
)

if candidate_path.exists():

    with open(candidate_path) as file:
        candidates = json.load(file)

    print(f"Candidates found: {len(candidates)}")

    for candidate in candidates:

        print("\nTitle:", candidate.get("title"))
        print("Owner:", candidate.get("owner"))
        print("Item ID:", candidate.get("id"))
        print("URL:", candidate.get("url"))
        print("Description:", candidate.get("snippet"))

else:

    print("2025 candidate file not found.")


# ============================================================
# 6. Weather coverage by year
# ============================================================

print("\n" + "=" * 80)
print("HISTORICAL WEATHER COVERAGE")
print("=" * 80)

weather = pd.read_csv(
    WEATHER / "weather_coverage_audit.csv",
    dtype={"station_id": str},
)

weather_summary = (
    weather.groupby("year")
    .agg(
        stations=("station_id", "nunique"),
        observations=("raw_observations", "sum"),
        mean_coverage=("coverage_pct", "mean"),
        median_coverage=("coverage_pct", "median"),
        minimum_coverage=("coverage_pct", "min"),
        stations_above_90=(
            "coverage_pct",
            lambda x: (x >= 90).sum(),
        ),
        stations_above_95=(
            "coverage_pct",
            lambda x: (x >= 95).sum(),
        ),
    )
)

print(
    weather_summary.round(2).to_string()
)

print(
    "\nTotal raw weather observations:",
    f"{weather['raw_observations'].sum():,}",
)

weather_summary.to_csv(
    AUDITS / "weather_annual_coverage.csv"
)

print("\n2025 WEATHER STATION COVERAGE")

weather_2025 = weather.loc[
    weather["year"].eq(2025)
].sort_values(
    "coverage_pct",
    ascending=False,
)

print(weather_2025.to_string(index=False))


# ============================================================
# 7. Inspect permanent traffic monitoring stations
# ============================================================

print("\n" + "=" * 80)
print("PERMANENT TRAFFIC MONITORING STATIONS")
print("=" * 80)

permanent_files = sorted(
    TRAFFIC.glob("*permanent*.parquet")
)

if not permanent_files:

    print("No permanent station Parquet files found.")

for path in permanent_files:

    stations = gpd.read_parquet(path)

    print(f"\nFile: {path.name}")
    print(f"Records: {len(stations):,}")
    print(f"Columns: {len(stations.columns)}")
    print(f"CRS: {stations.crs}")

    print("\nCOLUMN DEFINITIONS")

    records = []

    for col in stations.columns:

        if col == stations.geometry.name:
            continue

        nonmissing = stations[col].dropna()

        records.append(
            {
                "column": col,
                "dtype": str(stations[col].dtype),
                "nonmissing": len(nonmissing),
                "unique_values": nonmissing.nunique(),
                "examples": " | ".join(
                    nonmissing.astype(str)
                    .unique()[:5]
                ),
            }
        )

    station_audit = pd.DataFrame(records)

    print(station_audit.to_string(index=False))

    station_audit.to_csv(
        AUDITS / "permanent_station_field_audit.csv",
        index=False,
    )

    print("\nSAMPLE PERMANENT STATIONS")

    print(
        stations.drop(
            columns=stations.geometry.name
        ).head(10).to_string(index=False)
    )


# ============================================================
# 8. Raw data inventory
# ============================================================

print("\n" + "=" * 80)
print("RAW DATA STORAGE INVENTORY")
print("=" * 80)

storage_records = []

for directory in sorted(RAW.iterdir()):

    if not directory.is_dir():
        continue

    files = [
        path for path in directory.rglob("*")
        if path.is_file()
    ]

    total_bytes = sum(
        path.stat().st_size
        for path in files
    )

    storage_records.append(
        {
            "dataset": directory.name,
            "files": len(files),
            "size_mb": total_bytes / 1024**2,
            "size_gb": total_bytes / 1024**3,
        }
    )

storage = pd.DataFrame(storage_records)

print(storage.round(2).to_string(index=False))

print(
    f"\nTotal raw data size: "
    f"{storage['size_gb'].sum():.2f} GB"
)

storage.to_csv(
    AUDITS / "raw_data_storage_inventory.csv",
    index=False,
)

print("\nRemaining data audit completed!")
