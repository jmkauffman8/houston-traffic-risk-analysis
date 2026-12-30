from pathlib import Path

import requests
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "raw" / "boundaries"
OUTPUT.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://www2.census.gov/geo/tiger/TIGER2025"

COUNTIES = [
    "48015",  # Austin
    "48039",  # Brazoria
    "48071",  # Chambers
    "48157",  # Fort Bend
    "48167",  # Galveston
    "48201",  # Harris
    "48291",  # Liberty
    "48339",  # Montgomery
    "48473",  # Waller
]

DATASETS = {
    "counties": "COUNTY/tl_2025_us_county.zip",
    "cities": "PLACE/tl_2025_48_place.zip",
    "census_tracts": "TRACT/tl_2025_48_tract.zip",
}


def download_file(name, relative_url):

    path = OUTPUT / f"{name}.zip"

    if not path.exists():

        print(f"Downloading {name}...")

        response = requests.get(
            f"{BASE_URL}/{relative_url}",
            timeout=180,
        )
        response.raise_for_status()

        path.write_bytes(response.content)

    return gpd.read_file(path).to_crs("EPSG:4326")


# Download original geographic boundaries.
counties = download_file(
    "counties", DATASETS["counties"]
)

cities = download_file(
    "cities", DATASETS["cities"]
)

tracts = download_file(
    "census_tracts", DATASETS["census_tracts"]
)

# Restrict county boundaries to the study area.
counties = counties[
    counties["GEOID"].isin(COUNTIES)
].copy()

assert len(counties) == 9
assert set(counties["GEOID"]) == set(COUNTIES)

# Construct a unified regional boundary.
region = counties.geometry.union_all()

# Retain cities intersecting the study area.
cities = cities[
    cities.geometry.intersects(region)
].copy()

# Retain census tracts within the nine counties.
tracts = tracts[
    tracts["GEOID"].str[:5].isin(COUNTIES)
].copy()

# Save the regional datasets.
datasets = {
    "houston_counties": counties,
    "houston_cities": cities,
    "houston_census_tracts": tracts,
}

for name, gdf in datasets.items():

    path = OUTPUT / f"{name}.parquet"

    gdf.to_parquet(path, index=False)

    print(f"\n{name}")
    print(f"Records: {len(gdf):,}")
    print(f"CRS: {gdf.crs}")
    print(f"Missing geometry: {gdf.geometry.isna().sum()}")
    print(f"Saved: {path}")

print("\nAll geographic boundaries downloaded!")
