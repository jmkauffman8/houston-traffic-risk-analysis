from pathlib import Path

import requests
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
AUDITS = ROOT / "data/interim/audits"
AUDITS.mkdir(parents=True, exist_ok=True)

SEARCH_URL = "https://www.arcgis.com/sharing/rest/search"

SEARCH_TERMS = [
    "TxDOT roadway inventory",
    "TxDOT roadway inventory historical",
    "TxDOT roadbed inventory",
    "TxDOT speed limits",
    "TxDOT functional classification",
    "TxDOT number of lanes",
    "TxDOT highway network",
    "TxDOT roadway characteristics",
    "TxDOT roadway inventory 2016",
    "TxDOT roadway inventory 2020",
    "TxDOT roadway inventory 2025",
]

session = requests.Session()

items = {}
layer_records = []
field_records = []


# ============================================================
# 2. Discover relevant ArcGIS datasets
# ============================================================

for term in SEARCH_TERMS:

    print(f"\nSearching: {term}")

    response = session.get(
        SEARCH_URL,
        params={
            "q": f'{term} AND type:"Feature Service"',
            "f": "json",
            "num": 100,
            "sortField": "relevance",
        },
        timeout=60,
    )

    response.raise_for_status()
    result = response.json()

    if "error" in result:
        print(result["error"])
        continue

    matches = result.get("results", [])

    print(f"Results returned: {len(matches)}")

    for item in matches:

        item_id = item["id"]

        if item_id not in items:

            items[item_id] = {
                "item_id": item_id,
                "title": item.get("title"),
                "owner": item.get("owner"),
                "url": item.get("url"),
                "description": item.get("snippet"),
                "tags": " | ".join(
                    item.get("tags", [])
                ),
                "created": item.get("created"),
                "modified": item.get("modified"),
                "views": item.get("numViews"),
                "search_terms": term,
            }

        else:

            items[item_id]["search_terms"] += (
                " | " + term
            )


catalog = pd.DataFrame(items.values())

if catalog.empty:
    raise RuntimeError("No roadway datasets found.")

catalog["created"] = pd.to_datetime(
    catalog["created"],
    unit="ms",
    errors="coerce",
    utc=True,
)

catalog["modified"] = pd.to_datetime(
    catalog["modified"],
    unit="ms",
    errors="coerce",
    utc=True,
)

catalog.to_csv(
    AUDITS / "roadway_inventory_catalog.csv",
    index=False,
)

print(f"\nUnique datasets discovered: {len(catalog):,}")


# ============================================================
# 3. Inspect likely roadway datasets
# ============================================================

keywords = (
    "inventory|speed limit|functional class|"
    "roadbed|roadway|highway|lane"
)

candidates = catalog.loc[
    catalog["title"]
    .fillna("")
    .str.contains(
        keywords,
        case=False,
        regex=True,
    )
].copy()

candidates = candidates.sort_values(
    "views",
    ascending=False,
)

print("\nCANDIDATE ROADWAY DATASETS")

print(
    candidates[
        ["title", "owner", "modified", "item_id"]
    ].to_string(index=False)
)


# ============================================================
# 4. Inspect service layers and field definitions
# ============================================================

for _, item in candidates.iterrows():

    url = item["url"]

    if not isinstance(url, str) or not url:
        continue

    print(f"\nInspecting: {item['title']}")

    try:

        response = session.get(
            url,
            params={"f": "json"},
            timeout=45,
        )

        response.raise_for_status()
        service = response.json()

        if "error" in service:
            print(service["error"])
            continue

        # Some items point directly to a layer.
        if "fields" in service:

            layer_urls = [url.rstrip("/")]

        else:

            layer_urls = [
                f"{url.rstrip('/')}/{layer['id']}"
                for layer in service.get("layers", [])
            ]

        for layer_url in layer_urls:

            response = session.get(
                layer_url,
                params={"f": "json"},
                timeout=45,
            )

            response.raise_for_status()
            layer = response.json()

            if "error" in layer:
                print(layer["error"])
                continue

            fields = layer.get("fields", [])

            if not fields:
                continue

            field_names = [
                field["name"] for field in fields
            ]

            layer_records.append(
                {
                    "item_id": item["item_id"],
                    "dataset_title": item["title"],
                    "owner": item["owner"],
                    "layer_name": layer.get("name"),
                    "layer_url": layer_url,
                    "geometry_type": layer.get(
                        "geometryType"
                    ),
                    "field_count": len(fields),
                    "max_record_count": layer.get(
                        "maxRecordCount"
                    ),
                    "field_names": " | ".join(
                        field_names
                    ),
                }
            )

            for field in fields:

                field_records.append(
                    {
                        "item_id": item["item_id"],
                        "dataset_title": item["title"],
                        "layer_name": layer.get("name"),
                        "layer_url": layer_url,
                        "field_name": field["name"],
                        "field_alias": field.get("alias"),
                        "field_type": field.get("type"),
                    }
                )

            print(
                f"  {layer.get('name')}: "
                f"{len(fields)} fields"
            )

    except Exception as exc:

        print(f"  Inspection failed: {exc}")


# ============================================================
# 5. Export layer and field inventories
# ============================================================

layers = pd.DataFrame(layer_records)
fields = pd.DataFrame(field_records)

layers.to_csv(
    AUDITS / "roadway_inventory_layers.csv",
    index=False,
)

fields.to_csv(
    AUDITS / "roadway_inventory_fields.csv",
    index=False,
)

if fields.empty:
    raise RuntimeError(
        "No accessible roadway layer schemas found."
    )


# ============================================================
# 6. Identify potentially useful roadway attributes
# ============================================================

attribute_patterns = {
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
    "route_identifier": r"route|rte|gid",
    "linear_reference": r"dfo|milepoint",
    "reference_year": r"year|date",
}

search_text = (
    fields["field_name"].fillna("")
    + " "
    + fields["field_alias"].fillna("")
)

for attribute, pattern in attribute_patterns.items():

    fields[attribute] = search_text.str.contains(
        pattern,
        case=False,
        regex=True,
    )

coverage = (
    fields.groupby(
        [
            "dataset_title",
            "layer_name",
            "layer_url",
        ],
        dropna=False,
    )[list(attribute_patterns)]
    .any()
    .reset_index()
)

coverage["attribute_score"] = (
    coverage[list(attribute_patterns)]
    .sum(axis=1)
)

coverage = coverage.sort_values(
    "attribute_score",
    ascending=False,
)

coverage.to_csv(
    AUDITS / "roadway_inventory_attribute_coverage.csv",
    index=False,
)

print("\nTOP ROADWAY INVENTORY CANDIDATES")

print(
    coverage[
        [
            "dataset_title",
            "layer_name",
            "attribute_score",
        ]
    ].head(20).to_string(index=False)
)

print("\nTOP CANDIDATE ATTRIBUTE COVERAGE")

print(
    coverage[
        [
            "dataset_title",
            "layer_name",
            *attribute_patterns.keys(),
        ]
    ].head(10).to_string(index=False)
)


# ============================================================
# 7. Final summary
# ============================================================

print("\n" + "=" * 70)
print("ROADWAY INVENTORY DISCOVERY SUMMARY")
print("=" * 70)

print(f"Datasets discovered: {len(catalog):,}")
print(f"Candidate datasets: {len(candidates):,}")
print(f"Accessible layers: {len(layers):,}")
print(f"Field definitions inspected: {len(fields):,}")

print("\nAUDIT FILES")

for path in sorted(
    AUDITS.glob("roadway_inventory_*.csv")
):
    print(path.name)

print("\nRoadway inventory discovery completed!")
