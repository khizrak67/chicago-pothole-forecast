"""Download Chicago open data: pothole 311 requests, community area boundaries, resurfacing records."""
import json
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
BASE = "https://data.cityofchicago.org"
PAGE = 50_000


def soda(dataset: str, **params) -> pd.DataFrame:
    """Read every page of a Socrata query in a stable order."""
    frames, offset = [], 0
    while True:
        q = {"$order": ":id", **{f"${k}": v for k, v in params.items()}, "$limit": PAGE, "$offset": offset}
        r = requests.get(f"{BASE}/resource/{dataset}.json", params=q, timeout=180)
        r.raise_for_status()
        rows = r.json()
        frames.append(pd.DataFrame(rows))
        print(dataset, offset + len(rows))
        if len(rows) < PAGE:
            return pd.concat(frames, ignore_index=True)
        offset += PAGE


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    potholes = soda(
        "v6vf-nfxy",
        select="sr_number,sr_type,sr_short_code,status,created_date,closed_date,community_area,ward,latitude,longitude,duplicate,legacy_record",
        where="sr_type='Pothole in Street Complaint'",
    )
    potholes.to_parquet(RAW / "potholes_311.parquet")
    hist = soda("7as2-ds3y")
    hist.astype(str).to_parquet(RAW / "potholes_historical.parquet")
    # A resurfaced street gets a digging moratorium, so these rows date each resurfacing by address range.
    soda("ndbz-vy4e", where="moratorium_type='Street Resurfacing'").to_parquet(RAW / "resurfacing.parquet")
    geo = requests.get(f"{BASE}/resource/igwz-8jzy.geojson", params={"$limit": 100}, timeout=180)
    geo.raise_for_status()
    (RAW / "community_areas.geojson").write_text(json.dumps(geo.json()))


if __name__ == "__main__":
    main()
