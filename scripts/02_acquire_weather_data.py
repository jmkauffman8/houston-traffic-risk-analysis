from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

import pandas as pd
import requests
from tqdm import tqdm
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# 1. Project configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "data" / "raw" / "weather"
HOURLY = OUTPUT / "hourly"

OUTPUT.mkdir(parents=True, exist_ok=True)
HOURLY.mkdir(parents=True, exist_ok=True)

START_YEAR = 2016
END_YEAR = 2025

YEARS = list(range(START_YEAR, END_YEAR + 1))

# Greater Houston bounding box.
# Include nearby stations outside our county boundaries
# because they may still provide useful weather observations.
BBOX = {
    "xmin": -96.8,
    "xmax": -94.2,
    "ymin": 28.7,
    "ymax": 30.9,
}

STATION_URL = (
    "https://www.ncei.noaa.gov/pub/data/noaa/"
    "isd-history.csv"
)

DATA_URL = "https://noaa-global-hourly-pds.s3.amazonaws.com"

MAX_WORKERS = 4


# ============================================================
# 2. HTTP configuration
# ============================================================

def create_session():

    session = requests.Session()

    retry = Retry(
        total=4,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )

    adapter = HTTPAdapter(max_retries=retry)

    session.mount("https://", adapter)

    return session


# ============================================================
# 3. Download NOAA station inventory
# ============================================================

inventory_path = OUTPUT / "isd-history.csv"

if not inventory_path.exists():

    print("Downloading NOAA station inventory...")

    with create_session() as session:

        response = session.get(
            STATION_URL,
            timeout=120,
        )

        response.raise_for_status()

        inventory_path.write_bytes(response.content)


stations = pd.read_csv(
    inventory_path,
    dtype={
        "USAF": str,
        "WBAN": str,
        "BEGIN": str,
        "END": str,
    },
    low_memory=False,
)

stations.columns = stations.columns.str.strip()

stations["LAT"] = pd.to_numeric(
    stations["LAT"], errors="coerce"
)

stations["LON"] = pd.to_numeric(
    stations["LON"], errors="coerce"
)

stations["BEGIN"] = pd.to_datetime(
    stations["BEGIN"],
    format="%Y%m%d",
    errors="coerce",
)

stations["END"] = pd.to_datetime(
    stations["END"],
    format="%Y%m%d",
    errors="coerce",
)

# NOAA Global Hourly uses combined USAF and WBAN identifiers.
stations["station_id"] = (
    stations["USAF"].str.zfill(6)
    + stations["WBAN"].str.zfill(5)
)


# ============================================================
# 4. Identify regional weather stations
# ============================================================

regional = stations.loc[
    stations["LAT"].between(
        BBOX["ymin"], BBOX["ymax"]
    )
    & stations["LON"].between(
        BBOX["xmin"], BBOX["xmax"]
    )
    & (
        stations["BEGIN"]
        <= pd.Timestamp(f"{END_YEAR}-12-31")
    )
    & (
        stations["END"]
        >= pd.Timestamp(f"{START_YEAR}-01-01")
    )
].copy()

regional = regional.drop_duplicates(
    subset="station_id"
)

regional = regional.sort_values(
    ["STATION NAME", "station_id"]
)

regional.to_csv(
    OUTPUT / "houston_weather_stations.csv",
    index=False,
)

print("\nRegional candidate weather stations:")
print(f"Total stations: {len(regional):,}")

print(
    regional[
        [
            "station_id",
            "STATION NAME",
            "ICAO",
            "LAT",
            "LON",
            "BEGIN",
            "END",
        ]
    ].to_string(index=False)
)

if regional.empty:
    raise RuntimeError("No regional stations found.")


# ============================================================
# 5. Construct station-year download requests
# ============================================================

tasks = []

for _, station in regional.iterrows():

    for year in YEARS:

        year_start = pd.Timestamp(f"{year}-01-01")
        year_end = pd.Timestamp(f"{year}-12-31")

        # Only request years overlapping the station's
        # documented period of operation.
        if (
            station["BEGIN"] <= year_end
            and station["END"] >= year_start
        ):

            tasks.append(
                {
                    "station_id": station["station_id"],
                    "station_name": station["STATION NAME"],
                    "year": year,
                }
            )

print(f"\nStation-year requests: {len(tasks):,}")


# ============================================================
# 6. Download individual station-year files
# ============================================================

def download_station_year(task):

    station_id = task["station_id"]
    year = task["year"]

    year_folder = HOURLY / str(year)
    year_folder.mkdir(parents=True, exist_ok=True)

    path = year_folder / f"{station_id}.csv"
    temp_path = path.with_suffix(".part")

    result = {
        **task,
        "status": None,
        "bytes": 0,
        "error": None,
    }

    if path.exists() and path.stat().st_size > 0:

        result["status"] = "existing"
        result["bytes"] = path.stat().st_size

        return result

    url = f"{DATA_URL}/{year}/{station_id}.csv"

    try:

        with create_session() as session:

            with session.get(
                url,
                timeout=(30, 180),
                stream=True,
            ) as response:

                if response.status_code == 404:

                    result["status"] = "not_available"

                    return result

                response.raise_for_status()

                with open(temp_path, "wb") as f:

                    for chunk in response.iter_content(
                        chunk_size=65536
                    ):

                        if chunk:
                            f.write(chunk)

        # Confirm that the downloaded file is a NOAA CSV.
        header = pd.read_csv(
            temp_path,
            nrows=0,
        ).columns

        if not {"STATION", "DATE"}.issubset(header):
            raise ValueError("Unexpected CSV structure.")

        temp_path.replace(path)

        result["status"] = "downloaded"
        result["bytes"] = path.stat().st_size

    except Exception as exc:

        result["status"] = "failed"
        result["error"] = str(exc)

        temp_path.unlink(missing_ok=True)

    finally:

        time.sleep(0.25)

    return result


# ============================================================
# 7. Execute downloads
# ============================================================

results = []

with ThreadPoolExecutor(
    max_workers=MAX_WORKERS
) as executor:

    futures = [
        executor.submit(download_station_year, task)
        for task in tasks
    ]

    for future in tqdm(
        as_completed(futures),
        total=len(futures),
        desc="Downloading NOAA weather",
    ):

        results.append(future.result())


manifest = pd.DataFrame(results)

manifest = manifest.sort_values(
    ["station_id", "year"]
)

manifest.to_csv(
    OUTPUT / "weather_download_manifest.csv",
    index=False,
)

print("\nDOWNLOAD SUMMARY")

print(
    manifest["status"]
    .value_counts()
    .to_string()
)


# ============================================================
# 8. Audit observation coverage
# ============================================================

coverage_records = []

files = sorted(HOURLY.glob("*/*.csv"))

for path in tqdm(
    files,
    desc="Auditing weather coverage",
):

    year = int(path.parent.name)

    try:

        df = pd.read_csv(
            path,
            low_memory=False,
        )

        timestamps = pd.to_datetime(
            df["DATE"],
            errors="coerce",
            utc=True,
        )

        year_start = pd.Timestamp(
            f"{year}-01-01",
            tz="UTC",
        )

        year_end = pd.Timestamp(
            f"{year + 1}-01-01",
            tz="UTC",
        )

        valid = timestamps[
            (timestamps >= year_start)
            & (timestamps < year_end)
        ]

        # Multiple reports may occur within one hour.
        # Count unique observed hours, not raw rows.
        observed_hours = (
            valid.dt.floor("h").nunique()
        )

        expected_hours = int(
            (year_end - year_start)
            / pd.Timedelta(hours=1)
        )

        coverage_records.append(
            {
                "station_id": path.stem,
                "year": year,
                "raw_observations": len(df),
                "observed_hours": observed_hours,
                "expected_hours": expected_hours,
                "coverage_pct": round(
                    100 * observed_hours / expected_hours,
                    2,
                ),
                "first_observation": timestamps.min(),
                "last_observation": timestamps.max(),
                "has_temperature": "TMP" in df.columns,
                "has_visibility": "VIS" in df.columns,
                "has_wind": "WND" in df.columns,
                "has_dew_point": "DEW" in df.columns,
                "has_precipitation": "AA1" in df.columns,
            }
        )

    except Exception as exc:

        print(f"Audit error for {path}: {exc}")


coverage = pd.DataFrame(coverage_records)

if coverage.empty:
    raise RuntimeError("No weather files available to audit.")

coverage.to_csv(
    OUTPUT / "weather_coverage_audit.csv",
    index=False,
)

print("\nANNUAL WEATHER COVERAGE")

annual_summary = coverage.groupby("year").agg(
    stations=("station_id", "nunique"),
    observations=("raw_observations", "sum"),
    mean_coverage_pct=("coverage_pct", "mean"),
)

print(annual_summary.round(2).to_string())


# ============================================================
# 9. Identify consistently reporting stations
# ============================================================

station_summary = coverage.groupby(
    "station_id"
).agg(
    years_available=("year", "nunique"),
    total_observations=("raw_observations", "sum"),
    mean_coverage_pct=("coverage_pct", "mean"),
    minimum_coverage_pct=("coverage_pct", "min"),
)

station_summary = station_summary.reset_index()

station_summary = station_summary.merge(
    regional[
        [
            "station_id",
            "STATION NAME",
            "ICAO",
            "LAT",
            "LON",
        ]
    ],
    on="station_id",
    how="left",
)

station_summary = station_summary.sort_values(
    ["years_available", "mean_coverage_pct"],
    ascending=False,
)

station_summary.to_csv(
    OUTPUT / "weather_station_summary.csv",
    index=False,
)

print("\nTOP WEATHER STATIONS")

print(
    station_summary.head(20)
    .round(2)
    .to_string(index=False)
)

total_mb = (
    sum(path.stat().st_size for path in files)
    / 1024**2
)

print("\nFINAL SUMMARY")
print(f"Downloaded CSV files: {len(files):,}")
print(f"Unique stations: {coverage['station_id'].nunique():,}")
print(f"Total observations: {coverage['raw_observations'].sum():,}")
print(f"Total file size: {total_mb:,.1f} MB")

failed = manifest[
    manifest["status"] == "failed"
]

if not failed.empty:

    print("\nSome downloads failed. Review the manifest.")
    print("Rerun the script to retry missing files.")

    raise SystemExit(1)

print("\nWeather data acquisition completed!")
