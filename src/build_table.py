"""Clean the raw files and build one row per community area per week."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
FIRST_WEEK = "2011-01-03"


def monday(d: pd.Series) -> pd.Series:
    return d.dt.normalize() - pd.to_timedelta(d.dt.weekday, unit="D")


def load_complaints() -> pd.DataFrame:
    new = pd.read_parquet(RAW / "potholes_311.parquet")
    new = new[~new["legacy_record"]]  # old-system rows are taken from the historical file
    new = pd.DataFrame({
        "id": new["sr_number"], "created": pd.to_datetime(new["created_date"]), "area": new["community_area"],
        "duplicate": new["duplicate"], "source": "new"})
    old = pd.read_parquet(RAW / "potholes_historical.parquet").drop_duplicates("service_request_number")
    old = pd.DataFrame({
        "id": old["service_request_number"], "created": pd.to_datetime(old["creation_date"]),
        "area": old["community_area"], "duplicate": old["status"].str.contains("Dup"), "source": "old"})
    df = pd.concat([old, new], ignore_index=True)
    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df.loc[~df["area"].between(1, 77), "area"] = np.nan
    df["week"] = monday(df["created"])
    return df[df["week"] >= FIRST_WEEK]


def block_keys(prefix, name, suffix, hundred) -> pd.Series:
    return (prefix.astype(str).str.strip() + " " + name.astype(str).str.strip() + " "
            + suffix.fillna("").astype(str).str.strip() + " " + hundred.astype(int).astype(str))


def road_age(weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """Share of each area's known street blocks resurfaced in the previous 3 years (a stand-in for road age)."""
    old = pd.read_parquet(RAW / "potholes_historical.parquet")
    a = old["street_address"].str.extract(r"^(\d+)\s+([NSEW])\s+(.+)$")
    a["area"] = pd.to_numeric(old["community_area"], errors="coerce")
    a = a.dropna()
    a = a[a["area"].between(1, 77)]
    # Which community area is each hundred-block in? Use the most common area among old complaints there.
    a["block"] = a[1] + " " + a[2].str.strip() + " " + (a[0].astype(int) // 100).astype(str)
    lookup = a.groupby("block")["area"].agg(lambda s: s.mode().iloc[0]).astype(int)

    r = pd.read_parquet(RAW / "resurfacing.parquet").drop_duplicates()
    r["start"] = pd.to_datetime(r["start_date"])
    r["lo"] = r["street_address_begin"].astype(float).astype(int)
    r["hi"] = r["street_address_end"].astype(float).astype(int)
    r["hundred"] = [range(l // 100, max(l, h - 1) // 100 + 1) for l, h in zip(r["lo"], r["hi"])]
    r = r.explode("hundred")
    r["block"] = block_keys(r["street_address_prefix"], r["street_name"], r["street_name_suffix"], r["hundred"])
    r["block"] = r["block"].str.replace(r"\s+", " ", regex=True)
    r["area"] = r["block"].map(lookup)
    print(f"resurfaced blocks placed in a community area: {r['area'].notna().mean():.1%} of {len(r)}")
    r = r.dropna(subset=["area"])
    total = lookup.value_counts()
    rows = []
    for w in weeks[weeks.is_month_start | (weeks.day <= 7)]:
        recent = r[(r["start"] < w) & (r["start"] >= w - pd.DateOffset(years=3))]
        rows.append((recent.groupby("area")["block"].nunique() / total).rename(w))
    share = pd.DataFrame(rows).fillna(0).reindex(weeks).ffill().bfill()
    share.columns = share.columns.astype(int)
    share.index.name = "week"
    return share.rename_axis(columns="area").stack().rename("resurfaced_3y").reset_index()


def main() -> None:
    df = load_complaints()
    print("complaints", len(df), "without a community area", int(df["area"].isna().sum()))
    last = monday(pd.Series([df["created"].max()])).iloc[0]  # the running week is incomplete
    df = df[df["week"] < last]
    df.to_parquet(OUT / "complaints_clean.parquet")
    weeks = pd.date_range(FIRST_WEEK, last - pd.Timedelta(days=7), freq="W-MON", name="week")
    grid = pd.MultiIndex.from_product([range(1, 78), weeks], names=["area", "week"])
    counts = df.dropna(subset=["area"]).astype({"area": int}).groupby(["area", "week"]).agg(
        complaints=("id", "size"), unique_complaints=("duplicate", lambda s: int((~s).sum())))
    table = counts.reindex(grid, fill_value=0).reset_index()
    geo = json.loads((RAW / "community_areas.geojson").read_text())
    names = {int(f["properties"]["area_numbe"]): f["properties"]["community"].title() for f in geo["features"]}
    table["area_name"] = table["area"].map(names)
    weather = pd.read_csv(OUT / "weather_weekly.csv", parse_dates=["week"])
    table = table.merge(weather, on="week", how="left").merge(road_age(weeks), on=["area", "week"], how="left")
    table.to_parquet(OUT / "weekly_area.parquet")
    print(table.shape, table["week"].min(), table["week"].max())
    print(table.groupby(table.week.dt.year)[["complaints", "unique_complaints"]].sum().join(
        table.groupby(table.week.dt.year)["resurfaced_3y"].mean()))
    print(table.isna().sum()[lambda s: s > 0])


if __name__ == "__main__":
    main()
