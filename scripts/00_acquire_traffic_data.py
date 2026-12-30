from pathlib import Path
import json
import time

import requests
import geopandas as gpd
from tqdm import tqdm
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# 1. Project configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "raw" / "traffic_counts"
OUTPUT.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "aadt_roadway_segments": "0617f45bb1424fcf95a9b5b48fca8da1",
    "traffic_station_reference": "9335613534ff437aafe46bd97a376a8f",
    "permanent_count_stations": "e72104b23d684f81ab7a90e523861801",
}

# Generous bounding box around the Greater Houston region.
# Exact county filtering will occur during preprocessing.
BBOX = {
    "xmin": -96.8,
    "ymin": 28.7,
    "xmax": -94.2,
    "ymax": 30.9,
    "spatialReference": {"wkid": 4326},
}

BATCH_SIZE = 500


# ============================================================
# 2. Configure HTTP session and automatic retries
# ============================================================

SESSION = requests.Session()

retry = Retry(
    total=5,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET", "POST"],
)

adapter = HTTPAdapter(max_retries=retry)

SESSION.mount("https://", adapter)
SESSION.mount("http://", adapter)


def request_json(url, params=None, method="GET"):
    """Retrieve JSON from an ArcGIS REST endpoint."""

    if method == "POST":
        response = SESSION.post(
            url,
            data=params,
            timeout=180,
        )
    else:
        response = SESSION.get(
            url,
            params=params,
            timeout=180,
        )

    response.raise_for_status()

    data = response.json()

    if "error" in data:
        raise RuntimeError(data["error"])

    return data


# ============================================================
# 3. Resolve ArcGIS service URLs
# ============================================================

def resolve_layer(item_id):

    item = request_json(
        f"https://www.arcgis.com/sharing/rest/content/items/{item_id}",
        {"f": "json"},
    )

    service_url = item["url"].rstrip("/")

    if service_url.lower().endswith(
        ("featureserver", "mapserver")
    ):
        service = request_json(
            service_url,
            {"f": "json"},
        )

        layers = service.get("layers", [])

        if not layers:
            raise RuntimeError("No layers found in service.")

        layer_id = layers[0]["id"]
        service_url += f"/{layer_id}"

    return service_url


# ============================================================
# 4. Download individual geographic datasets
# ============================================================

def download_layer(name, item_id):

    print("\n" + "=" * 65)
    print(f"Downloading {name}")
    print("=" * 65)

    output_path = OUTPUT / f"{name}.parquet"

    # Avoid downloading completed datasets again.
    if output_path.exists():
        print(f"Already downloaded: {output_path.name}")
        return

    layer_url = resolve_layer(item_id)
    query_url = layer_url + "/query"

    print(f"Service: {layer_url}")

    metadata = request_json(
        layer_url,
        {"f": "json"},
    )

    # Preserve the original data dictionary.
    with open(
        OUTPUT / f"{name}_metadata.json", "w"
    ) as f:
        json.dump(metadata, f, indent=2)

    oid_field = metadata.get("objectIdField")

    if not oid_field:
        oid_field = next(
            field["name"]
            for field in metadata["fields"]
            if field["type"] == "esriFieldTypeOID"
        )

    # Restrict downloads to the Houston region.
    spatial_filter = {
        "where": "1=1",
        "geometry": json.dumps(BBOX),
        "geometryType": "esriGeometryEnvelope",
        "spatialRel": "esriSpatialRelIntersects",
        "inSR": 4326,
    }

    # Independently verify the expected record count.
    count_response = request_json(
        query_url,
        {
            **spatial_filter,
            "returnCountOnly": "true",
            "f": "json",
        },
        method="POST",
    )

    expected_count = count_response["count"]

    print(f"Expected regional records: {expected_count:,}")

    if expected_count == 0:
        raise RuntimeError(f"No records found for {name}")

    # Retrieve the matching object IDs.
    id_response = request_json(
        query_url,
        {
            **spatial_filter,
            "returnIdsOnly": "true",
            "f": "json",
        },
        method="POST",
    )

    object_ids = sorted(
        set(id_response.get("objectIds") or [])
    )

    print(f"Object IDs returned: {len(object_ids):,}")

    # Never silently accept a truncated ID response.
    if len(object_ids) != expected_count:
        raise RuntimeError(
            f"Object ID count mismatch: "
            f"expected {expected_count:,}, "
            f"received {len(object_ids):,}"
        )

    batch_size = min(
        BATCH_SIZE,
        metadata.get("maxRecordCount", 1000),
    )

    features = []

    # Download geographic records using POST requests.
    for start in tqdm(
        range(0, len(object_ids), batch_size),
        desc=name,
    ):

        batch = object_ids[start:start + batch_size]

        data = request_json(
            query_url,
            {
                "objectIds": ",".join(map(str, batch)),
                "outFields": "*",
                "returnGeometry": "true",
                "returnM": "false",
                "returnZ": "false",
                "outSR": 4326,
                "f": "geojson",
            },
            method="POST",
        )

        batch_features = data.get("features", [])

        if len(batch_features) != len(batch):
            raise RuntimeError(
                f"Incomplete batch: "
                f"expected {len(batch)}, "
                f"received {len(batch_features)}"
            )

        features.extend(batch_features)

        # Avoid unnecessarily aggressive API requests.
        time.sleep(0.15)

    # Convert to a geographic dataframe.
    gdf = gpd.GeoDataFrame.from_features(
        features,
        crs="EPSG:4326",
    )

    # ========================================================
    # 5. Validate downloaded records
    # ========================================================

    assert len(gdf) == expected_count, (
        "Final record count mismatch"
    )

    if oid_field in gdf.columns:

        assert gdf[oid_field].is_unique, (
            "Duplicate object IDs detected"
        )

        assert set(gdf[oid_field]) == set(object_ids), (
            "Downloaded object IDs do not match requested IDs"
        )

    missing_geometry = gdf.geometry.isna().sum()

    print(f"\nDownloaded records: {len(gdf):,}")
    print(f"Columns: {len(gdf.columns)}")
    print(f"Missing geometries: {missing_geometry:,}")
    print(f"Geometry types: {gdf.geom_type.unique()}")
    print(f"CRS: {gdf.crs}")

    # Save attributes and geometry together.
    gdf.to_parquet(
        output_path,
        index=False,
    )

    print(f"Saved to: {output_path}")

    return gdf


# ============================================================
# 6. Execute all downloads
# ============================================================

if __name__ == "__main__":

    failures = []

    for name, item_id in DATASETS.items():

        try:
            download_layer(name, item_id)

        except Exception as exc:
            print(f"\nERROR downloading {name}: {exc}")
            failures.append(name)

    print("\n" + "=" * 65)
    print("DOWNLOAD SUMMARY")
    print("=" * 65)

    for name in DATASETS:

        path = OUTPUT / f"{name}.parquet"

        if name in failures:
            status = "FAILED"
        elif path.exists():
            status = "SUCCESS"
        else:
            status = "MISSING"

        print(f"{name}: {status}")

    if failures:
        raise SystemExit(1)

    print("\nAll traffic GIS downloads completed!")
