from pathlib import Path
import json
import time

import requests
import pandas as pd
import geopandas as gpd

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# 1. Project configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "data/raw/road_network"
AUDITS = ROOT / "data/interim/audits"

OUTPUT.mkdir(parents=True, exist_ok=True)
AUDITS.mkdir(parents=True, exist_ok=True)

ARCGIS = "https://www.arcgis.com/sharing/rest"

# Previously validated regional bounding box.
BBOX = {
    "xmin": -96.8,
    "ymin": 28.7,
    "xmax": -94.2,
    "ymax": 30.9,
    "spatialReference": {"wkid": 4326},
}

ITEMS = {
    2016: "e9917c538a1845ac9274bf8a5a9a586a",
    2017: "f7bb44b1a89e4c98a4f5105aa821580f",
    2018: "dddd86b46f1343f38088790831d94526",
    2019: "9466b4e7c8c94af08d508078ec9e1742",
    2020: "56424b707ad649cf929f59c3904ee6fd",
    2021: "0918546bef81435ca1660a1991722484",
    2022: "e24e79b1be1447cfa6d2ae143e62eca7",
    2023: "4dab4cf24b1c4763b6eb6e43d2ea426d",
    2024: "642771fd43d8441b93ed25379446e91d",
}

BATCH_SIZE = 500
FORCE_DOWNLOAD = False


# ============================================================
# 2. Configure resilient HTTP requests
# ============================================================

session = requests.Session()

retry = Retry(
    total=5,
    connect=5,
    read=5,
    backoff_factor=2,
    status_forcelist=[
        429, 500, 502, 503, 504
    ],
    allowed_methods=["GET", "POST"],
)

session.mount(
    "https://",
    HTTPAdapter(max_retries=retry),
)


def request_json(url, params=None, method="GET"):

    params = params or {}

    for attempt in range(5):

        try:

            if method == "POST":

                response = session.post(
                    url,
                    data=params,
                    timeout=180,
                )

            else:

                response = session.get(
                    url,
                    params=params,
                    timeout=120,
                )

            response.raise_for_status()

            result = response.json()

            if "error" in result:
                raise RuntimeError(result["error"])

            return result

        except Exception as exc:

            if attempt == 4:
                raise

            wait = 2 ** (attempt + 1)

            print(
                f"Request failed: {exc}. "
                f"Retrying in {wait}s."
            )

            time.sleep(wait)


# ============================================================
# 3. Search for a potential 2025 inventory
# ============================================================

print("\nSEARCHING FOR 2025 ROADWAY INVENTORY")

search = request_json(
    f"{ARCGIS}/search",
    {
        "q": (
            'owner:TPP_GIS AND '
            '"Roadway Inventory" AND 2025 '
            'AND type:"Feature Service"'
        ),
        "f": "json",
        "num": 100,
    },
)

candidates_2025 = []

for item in search.get("results", []):

    title = item.get("title", "")

    if (
        "2025" in title
        and "roadway inventory" in title.lower()
    ):

        candidates_2025.append(item)

        print(
            f"Candidate: {title} | "
            f"{item['id']}"
        )

with open(
    OUTPUT / "roadway_inventory_2025_candidates.json",
    "w",
) as file:

    json.dump(
        candidates_2025,
        file,
        indent=2,
    )

# Do not automatically select an ambiguous inventory.
if len(candidates_2025) == 1:

    candidate = candidates_2025[0]

    print(
        "\nPotential 2025 inventory found. "
        "Review its scope before adding it "
        "to the download list."
    )

elif len(candidates_2025) > 1:

    print(
        "\nMultiple 2025 candidates found. "
        "Manual selection required."
    )

else:

    print(
        "\nNo unambiguous 2025 inventory found."
    )


# ============================================================
# 4. Load previously discovered layer metadata
# ============================================================

catalog_path = (
    AUDITS / "roadway_inventory_layers.csv"
)

catalog = pd.read_csv(catalog_path)

manifest = []
all_fields = []


# ============================================================
# 5. Resolve each historical inventory layer
# ============================================================

def resolve_layer(item_id):

    item = request_json(
        f"{ARCGIS}/content/items/{item_id}",
        {"f": "json"},
    )

    if item.get("owner") != "TPP_GIS":

        raise RuntimeError(
            f"Unexpected owner: {item.get('owner')}"
        )

    candidates = catalog.loc[
        catalog["item_id"].eq(item_id)
        & catalog["geometry_type"].eq(
            "esriGeometryPolyline"
        )
    ].drop_duplicates("layer_url")

    if candidates.empty:

        raise RuntimeError(
            f"No polyline layer found for {item_id}"
        )

    if len(candidates) != 1:

        raise RuntimeError(
            "Multiple distinct polyline layers found. "
            "Manual selection required:\n"
            + candidates[
                ["layer_name", "layer_url"]
            ].to_string(index=False)
        )

    layer_url = candidates.iloc[0]["layer_url"]

    layer = request_json(
        layer_url,
        {"f": "json"},
    )

    return item, layer_url, layer


# ============================================================
# 6. Download a single inventory year
# ============================================================

def download_year(year, item_id):

    output_path = (
        OUTPUT / f"roadway_inventory_{year}.parquet"
    )

    metadata_path = (
        OUTPUT / f"roadway_inventory_{year}_metadata.json"
    )

    print("\n" + "=" * 70)
    print(f"ROADWAY INVENTORY {year}")
    print("=" * 70)

    # Resume from a validated completed download.
    if (
        output_path.exists()
        and metadata_path.exists()
        and not FORCE_DOWNLOAD
    ):

        with open(metadata_path) as file:
            metadata = json.load(file)

        existing = gpd.read_parquet(output_path)

        oid_field = metadata["object_id_field"]

        valid_existing = (
            metadata.get("status") == "complete"
            and metadata.get("item_id") == item_id
            and metadata.get("bbox") == BBOX
            and len(existing) == metadata["feature_count"]
            and oid_field in existing.columns
            and existing[oid_field].notna().all()
            and existing[oid_field].is_unique
            and existing.geometry.notna().all()
            and existing.crs is not None
        )

        if valid_existing:

            print(
                f"Already downloaded: "
                f"{len(existing):,} features"
            )

            return metadata

        print(
            "Existing file failed validation. "
            "Downloading again."
        )

    item, layer_url, layer = resolve_layer(item_id)

    print(f"Dataset: {item.get('title')}")
    print(f"Owner: {item.get('owner')}")
    print(f"Layer: {layer.get('name')}")
    print(f"URL: {layer_url}")
    print(f"Fields: {len(layer.get('fields', []))}")

    oid_field = layer.get("objectIdField")

    if not oid_field:

        oid_fields = [
            field["name"]
            for field in layer.get("fields", [])
            if field.get("type") == "esriFieldTypeOID"
        ]

        if len(oid_fields) != 1:

            raise RuntimeError(
                "Unable to identify object ID field."
            )

        oid_field = oid_fields[0]

    query_url = (
        layer_url.rstrip("/") + "/query"
    )

    spatial_query = {
        "where": "1=1",
        "geometry": json.dumps(BBOX),
        "geometryType": "esriGeometryEnvelope",
        "spatialRel": "esriSpatialRelIntersects",
        "inSR": 4326,
    }

    # Independently retrieve the expected count.
    count_result = request_json(
        query_url,
        {
            **spatial_query,
            "returnCountOnly": "true",
            "f": "json",
        },
        method="POST",
    )

    expected_count = int(count_result["count"])

    # Retrieve every object ID within the region.
    id_result = request_json(
        query_url,
        {
            **spatial_query,
            "returnIdsOnly": "true",
            "f": "json",
        },
        method="POST",
    )

    object_ids = sorted(
        set(id_result.get("objectIds") or [])
    )

    print(f"Expected features: {expected_count:,}")
    print(f"Unique object IDs: {len(object_ids):,}")

    if expected_count != len(object_ids):

        raise RuntimeError(
            "Count and object ID totals disagree."
        )

    if not object_ids:

        raise RuntimeError(
            "No roadway features found in region."
        )

    max_records = int(
        layer.get("maxRecordCount") or BATCH_SIZE
    )

    batch_size = min(
        BATCH_SIZE,
        max_records,
    )

    frames = []

    def fetch_batch(batch):

        result = request_json(
            query_url,
            {
                "objectIds": ",".join(
                    map(str, batch)
                ),
                "outFields": "*",
                "returnGeometry": "true",
                "outSR": 4326,
                "f": "geojson",
            },
            method="POST",
        )

        features = result.get("features", [])

        # Split truncated responses into smaller batches.
        if (
            result.get("exceededTransferLimit")
            or len(features) != len(batch)
        ):

            if len(batch) == 1:

                raise RuntimeError(
                    f"Incomplete feature response: {batch}"
                )

            middle = len(batch) // 2

            return (
                fetch_batch(batch[:middle])
                + fetch_batch(batch[middle:])
            )

        frame = gpd.GeoDataFrame.from_features(
            features,
            crs="EPSG:4326",
        )

        if oid_field not in frame.columns:

            raise RuntimeError(
                f"Object ID field missing: {oid_field}"
            )

        returned_ids = set(
            frame[oid_field].astype(int)
        )

        if returned_ids != set(batch):

            raise RuntimeError(
                "Returned object IDs do not match request."
            )

        return [frame]

    for start in range(
        0,
        len(object_ids),
        batch_size,
    ):

        batch = object_ids[
            start:start + batch_size
        ]

        frames.extend(fetch_batch(batch))

        completed = min(
            start + batch_size,
            len(object_ids),
        )

        batch_number = start // batch_size

        if (
            batch_number % 10 == 0
            or completed == len(object_ids)
        ):

            print(
                f"Downloaded {completed:,} / "
                f"{len(object_ids):,} "
                f"({completed / len(object_ids):.1%})"
            )

        time.sleep(0.1)

    roads = gpd.GeoDataFrame(
        pd.concat(
            frames,
            ignore_index=True,
        ),
        geometry="geometry",
        crs="EPSG:4326",
    )

    # Validate downloaded feature completeness.
    if len(roads) != expected_count:

        raise RuntimeError(
            "Final feature count mismatch."
        )

    if roads[oid_field].duplicated().any():

        raise RuntimeError(
            "Duplicate object IDs detected."
        )

    if set(
        roads[oid_field].astype(int)
    ) != set(object_ids):

        raise RuntimeError(
            "Final object ID set mismatch."
        )

    if roads.geometry.isna().any():

        raise RuntimeError(
            "Missing roadway geometries detected."
        )

    if roads.geometry.is_empty.any():

        raise RuntimeError(
            "Empty roadway geometries detected."
        )

    roads["inventory_year"] = year
    roads["source_item_id"] = item_id

    # Keep raw features intact.
    # Exact county clipping happens during preprocessing.
    temp_path = output_path.with_suffix(
        ".tmp.parquet"
    )

    roads.to_parquet(
        temp_path,
        index=False,
    )

    temp_path.replace(output_path)

    metadata = {
        "year": year,
        "item_id": item_id,
        "title": item.get("title"),
        "owner": item.get("owner"),
        "layer_name": layer.get("name"),
        "layer_url": layer_url,
        "object_id_field": oid_field,
        "feature_count": len(roads),
        "column_count": len(roads.columns),
        "missing_geometry": int(
            roads.geometry.isna().sum()
        ),
        "invalid_geometry": int(
            (~roads.geometry.is_valid).sum()
        ),
        "crs": str(roads.crs),
        "bbox": BBOX,
        "size_mb": round(
            output_path.stat().st_size / 1024**2,
            2,
        ),
        "status": "complete",
        "downloaded_at": pd.Timestamp.now(
            tz="UTC"
        ).isoformat(),
        "item_metadata": item,
        "layer_metadata": layer,
    }

    with open(metadata_path, "w") as file:

        json.dump(
            metadata,
            file,
            indent=2,
        )

    print("\nYEAR COMPLETED")

    print(f"Features: {len(roads):,}")
    print(f"Columns: {len(roads.columns):,}")
    print(f"File size: {metadata['size_mb']} MB")

    return metadata


# ============================================================
# 7. Download all available historical inventories
# ============================================================

for year, item_id in sorted(ITEMS.items()):

    try:

        metadata = download_year(
            year,
            item_id,
        )

        manifest.append(
            {
                key: value
                for key, value in metadata.items()
                if key not in [
                    "item_metadata",
                    "layer_metadata",
                    "bbox",
                ]
            }
        )

        for field in metadata[
            "layer_metadata"
        ].get("fields", []):

            all_fields.append(
                {
                    "year": year,
                    "field_name": field["name"],
                    "field_alias": field.get("alias"),
                    "field_type": field.get("type"),
                }
            )

    except Exception as exc:

        print(
            f"\nFAILED {year}: {exc}"
        )

        manifest.append(
            {
                "year": year,
                "item_id": item_id,
                "status": "failed",
                "error": str(exc),
            }
        )

    # Update manifest after each year.
    pd.DataFrame(manifest).to_csv(
        AUDITS / "roadway_inventory_download_manifest.csv",
        index=False,
    )

    pd.DataFrame(all_fields).to_csv(
        AUDITS / "roadway_inventory_historical_fields.csv",
        index=False,
    )


# ============================================================
# 8. Compare historical schemas
# ============================================================

field_df = pd.DataFrame(all_fields)

if not field_df.empty:

    field_df["normalized_field"] = (
        field_df["field_name"]
        .str.upper()
        .str.strip()
    )

    schema = pd.crosstab(
        field_df["normalized_field"],
        field_df["year"],
    ).gt(0)

    schema["years_present"] = schema.sum(axis=1)

    schema = schema.sort_values(
        "years_present",
        ascending=False,
    )

    schema.to_csv(
        AUDITS / "roadway_inventory_schema_comparison.csv"
    )

    print("\nHISTORICAL SCHEMA SUMMARY")

    print(
        schema["years_present"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nCOMMON FIELDS ACROSS DOWNLOADED YEARS")

    common = schema.loc[
        schema["years_present"].eq(
            field_df["year"].nunique()
        )
    ]

    for field in common.index:
        print(field)


# ============================================================
# 9. Final acquisition summary
# ============================================================

summary = pd.DataFrame(manifest)

print("\n" + "=" * 70)
print("HISTORICAL ROADWAY INVENTORY SUMMARY")
print("=" * 70)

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
    col for col in display_columns
    if col in summary.columns
]

print(
    summary[display_columns]
    .to_string(index=False)
)

successful = summary.loc[
    summary["status"].eq("complete")
]

print(
    f"\nSuccessful inventory years: "
    f"{len(successful)} / {len(ITEMS)}"
)

if not successful.empty:

    print(
        f"Total roadway features: "
        f"{successful['feature_count'].sum():,.0f}"
    )

    print(
        f"Total data size: "
        f"{successful['size_mb'].sum():,.2f} MB"
    )

print("\nOUTPUT FILES")

for path in sorted(OUTPUT.glob("*.parquet")):

    print(
        f"{path.name}: "
        f"{path.stat().st_size / 1024**2:.2f} MB"
    )

if len(successful) != len(ITEMS):

    print(
        "\nSome inventory years failed. "
        "Review the manifest and rerun."
    )

    raise SystemExit(1)

print(
    "\nHistorical roadway inventory "
    "acquisition completed!"
)
