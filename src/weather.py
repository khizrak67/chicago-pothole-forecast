"""Download NOAA GHCN-Daily for Chicago O'Hare and Midway; build weekly freeze-thaw features."""
import io
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
YEAR_URL = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_year/{}.csv"
URL = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{}.csv"
STATIONS = {"ohare": "USW00094846", "midway": "USW00014819"}
START = "2010-12-01"


def latest_rows() -> pd.DataFrame:
    """The yearly file runs several days fresher than the per-station files. It is sorted by date, so read its tail."""
    r = requests.get(YEAR_URL.format(pd.Timestamp.now().year), headers={"Range": "bytes=-40000000"}, timeout=180)
    r.raise_for_status()
    text = r.content.decode().split("\n", 1)[1]
    cols = ["ID", "DATE", "ELEMENT", "DATA_VALUE", "M_FLAG", "Q_FLAG", "S_FLAG", "OBS_TIME"]
    return pd.read_csv(io.StringIO(text), names=cols, dtype={"DATE": str}, low_memory=False)


def load_station(station: str, latest: pd.DataFrame) -> pd.DataFrame:
    raw = pd.read_csv(URL.format(station), dtype={"DATE": str}, low_memory=False)
    raw = pd.concat([raw, latest[latest["ID"] == station]]).drop_duplicates(["DATE", "ELEMENT"], keep="first")
    raw = raw[raw["Q_FLAG"].isna() & raw["ELEMENT"].isin(["TMAX", "TMIN", "PRCP", "SNOW", "SNWD"])]
    raw["DATE"] = pd.to_datetime(raw["DATE"], format="%Y%m%d")
    wide = raw.pivot_table(index="DATE", columns="ELEMENT", values="DATA_VALUE", aggfunc="first")
    wide = wide[wide.index >= START]
    out = pd.DataFrame(index=wide.index)
    out["tmax_f"] = wide["TMAX"] / 10 * 9 / 5 + 32
    out["tmin_f"] = wide["TMIN"] / 10 * 9 / 5 + 32
    out["precip_in"] = wide["PRCP"] / 254
    out["snow_in"] = wide["SNOW"] / 25.4
    out["snow_depth_in"] = wide["SNWD"] / 25.4
    return out


def main() -> None:
    latest = latest_rows()
    ohare = load_station(STATIONS["ohare"], latest)
    midway = load_station(STATIONS["midway"], latest)
    days = pd.date_range(START, ohare.index.max(), name="date")
    # O'Hare is the primary station; Midway fills its gaps.
    daily = ohare.reindex(days).combine_first(midway.reindex(days))
    print("missing days per column\n", daily.isna().sum())
    known = daily["tmax_f"].notna() & daily["tmin_f"].notna()
    daily["freeze_thaw"] = ((daily["tmin_f"] < 32) & (daily["tmax_f"] > 32)).astype(float).where(known)
    # No weekly salt tonnage is published. This flags days when salting is likely: snow, or precipitation below freezing.
    daily["salting_weather"] = (
        (daily["snow_in"].fillna(0) >= 0.1) | ((daily["precip_in"].fillna(0) >= 0.01) & (daily["tmin_f"] <= 32))
    ).astype(int)
    daily.to_csv(ROOT / "data/processed/weather_daily.csv")

    weekly = daily.resample("W-SUN", label="left", closed="right").agg(
        freeze_thaw_days=("freeze_thaw", "sum"),
        salting_days=("salting_weather", "sum"),
        snow_in=("snow_in", "sum"),
        precip_in=("precip_in", "sum"),
        tmin_mean=("tmin_f", "mean"),
        tmax_mean=("tmax_f", "mean"),
        days_observed=("tmax_f", "count"),
    )
    weekly.index = weekly.index + pd.Timedelta(days=1)  # Monday that starts the week
    weekly.index.name = "week"
    weekly.to_csv(ROOT / "data/processed/weather_weekly.csv")
    print(weekly.tail(4), len(weekly))
    print(daily.groupby(daily.index.year)["freeze_thaw"].sum())


if __name__ == "__main__":
    main()
