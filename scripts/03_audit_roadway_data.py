from pathlib import Path

import geopandas as gpd
import pandas as pd


# ============================================================
# 1. Project configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAFFIC = ROOT / "data" / "raw" / "traffic_counts"
BOUNDARIES = ROOT / "data" / "raw" / "boundaries"

OUTPUT = ROOT / "data" / "interim" / "audits"
OUTPUT.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


# ============================================================
# 2. Identify existing traffic datasets
# ============================================================

files = sorted(TRAFFIC.rglob("*.parquet"))

if not files:
    raise RuntimeError("No traffic parquet files found.")

print("\nAVAILABLE TRAFFIC DATASETS")

for path in files:
    print(f"{path.name}: {path.stat().st_size / 1024**2:.2f} MB")


# ============================================================
# 3. Audit every traffic dataset
# ============================================================

for path in files:

    print("\n" + "=" * 80)
    print(path.name)
    print("=" * 80)

    try:
        df = gpd.read_parquet(path)
    except ValueError:
        df = pd.read_parquet(path)

    print(f"\nRows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")

    if isinstance(df, gpd.GeoDataFrame):

        print(f"CRS: {df.crs}")
        print(f"Missing geometry: {df.geometry.isna().sum():,}")

        print("\nGeometry types:")
        print(df.geom_type.value_counts().to_string())

        print("\nGeographic bounds:")
        print(df.total_bounds)

    # Audit every field.
    records = []

    for column in df.columns:

        series = df[column]

        nonmissing = series.dropna()

        examples = (
            nonmissing.astype(str)
            .drop_duplicates()
            .head(5)
            .tolist()
        )

        records.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "nonmissing": int(series.notna().sum()),
                "missing": int(series.isna().sum()),
                "missing_pct": round(
                    100 * series.isna().mean(), 2
                ),
                "unique_values": series.nunique(),
                "examples": " | ".join(examples),
            }
        )

    audit = pd.DataFrame(records)

    print("\nCOLUMN AUDIT")

    print(
        audit[
            [
                "column",
                "dtype",
                "missing_pct",
                "unique_values",
                "examples",
            ]
        ].to_string(index=False)
    )

    audit.to_csv(
        OUTPUT / f"{path.stem}_column_audit.csv",
        index=False,
    )

    # Identify potentially useful roadway characteristics.
    keywords = [
        "speed",
        "lane",
        "shoulder",
        "median",
        "surface",
        "func",
        "class",
        "route",
        "road",
        "length",
        "mile",
        "aadt",
        "truck",
        "access",
        "urban",
        "rural",
        "divided",
        "width",
        "year",
        "county",
        "cnty",
        "segment",
        "ref",
        "rte",
        "rdbd",
        "pave",
        "spd",
    ]

    relevant = [
        col for col in df.columns
        if any(
            keyword in col.lower()
            for keyword in keywords
        )
    ]

    print("\nPOTENTIALLY RELEVANT ROADWAY FIELDS")

    for col in relevant:
        print(col)


# ============================================================
# 4. Validate geographic acquisition bounds
# ============================================================

counties_path = BOUNDARIES / "houston_counties.parquet"

if counties_path.exists():

    counties = gpd.read_parquet(counties_path)
    counties = counties.to_crs("EPSG:4326")

    xmin, ymin, xmax, ymax = counties.total_bounds

    print("\n" + "=" * 80)
    print("GEOGRAPHIC COVERAGE CHECK")
    print("=" * 80)

    print("\nActual nine-county bounding box:")

    print(f"xmin: {xmin}")
    print(f"ymin: {ymin}")
    print(f"xmax: {xmax}")
    print(f"ymax: {ymax}")

    previous_bbox = {
        "xmin": -96.8,
        "ymin": 28.7,
        "xmax": -94.2,
        "ymax": 30.9,
    }

    covers_region = (
        previous_bbox["xmin"] <= xmin
        and previous_bbox["ymin"] <= ymin
        and previous_bbox["xmax"] >= xmax
        and previous_bbox["ymax"] >= ymax
    )

    print(
        "\nPrevious acquisition bounding box "
        f"covers entire region: {covers_region}"
    )

    if not covers_region:

        print(
            "WARNING: Some portions of the study region "
            "may fall outside our original acquisition bounds."
        )


print("\nRoadway data audit completed!")
print(f"Audit files saved to: {OUTPUT}")
