"""Write docs/data.js, the data behind the dashboard page docs/index.html."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def map_paths():
    """Turn the community area borders into SVG paths that fit a 476 x 584 drawing."""
    k = np.cos(np.radians(41.84))
    x0, y0, s = -87.945, 42.03, 1500
    rows = []
    for f in read_json("data/raw/community_areas.geojson")["features"]:
        g = shape(f["geometry"]).simplify(0.0004)
        polys = getattr(g, "geoms", [g])
        d = "".join("M" + "L".join(f"{(x - x0) * k * s:.1f},{(y0 - y) * s:.1f}" for x, y in p.exterior.coords) + "Z"
                    for p in polys)
        rows.append({"area": int(f["properties"]["area_numbe"]), "path": d})
    return pd.DataFrame(rows)


def areas(backtest, weekly):
    ranks = pd.read_csv(ROOT / "outputs/sql/worst_neighborhoods.csv")
    m = map_paths().merge(weekly[["area", "area_name"]].drop_duplicates(), on="area").merge(ranks, on="area_name")
    last = backtest[backtest["week"] == backtest["week"].max()]
    m = m.merge(last[["area", "complaints", "XGBoost"]].rename(
        columns={"complaints": "latest_actual", "XGBoost": "latest_forecast"}), on="area")
    m["latest_forecast"] = m["latest_forecast"].astype(float).round(1)
    m["complaints_per_year"] = (m["complaints"] / 5).round(0).astype(int)
    return m.drop(columns="complaints").sort_values("rank_total")


def city(weekly):
    return weekly.groupby("week").agg(
        complaints=("complaints", "sum"), freeze_thaw_days=("freeze_thaw_days", "first"),
        snow_in=("snow_in", "first")).round(2).reset_index()


def forecasts(backtest):
    f = backtest[["area", "week", "complaints", "XGBoost", "Average of last 4 weeks"]].copy()
    f.columns = ["area", "week", "actual", "forecast", "baseline"]
    f[["forecast", "baseline"]] = f[["forecast", "baseline"]].astype(float).round(1)
    return f[f["week"] >= "2025-01-01"]


def scores(results):
    s = pd.DataFrame(results["scores"])
    s = s[~s["model"].str.contains(",")]  # leave out the versions without weather or road age
    s["kind"] = np.where(s["model"].isin(["Linear regression", "Random forest", "XGBoost"]), "model", "baseline")
    return s.round(4).sort_values("MAE")


def gains(results):
    return pd.DataFrame([{"comparison": k, "pct_lower": v[0], "lo": v[1], "hi": v[2]}
                         for k, v in results["improvement_pct"].items()]).round(2)


def effects(stats):
    d = stats["drivers"]
    rows = [
        ("naive", "Freeze-thaw days, season ignored", stats["naive_no_controls"]),
        ("adjusted", "Freeze-thaw days, season and weather held equal", stats["main"]),
        ("cold", "10°F colder, 4 to 8 weeks earlier", d["10F colder, 4 to 8 weeks earlier"]),
        ("precip", "1 inch more rain or melted snow, last 4 weeks", d["1 inch more precipitation, last 4 weeks"]),
        ("snow", "1 inch more snow, 4 to 8 weeks earlier", d["1 inch more snow, 4 to 8 weeks earlier"]),
    ]
    return pd.DataFrame([{"key": k, "label": label, "pct": e["pct"], "lo": e["lo"], "hi": e["hi"]}
                         for k, label, e in rows]).round(1)


def main():
    backtest = pd.read_parquet(ROOT / "outputs/backtest.parquet")
    weekly = pd.read_parquet(ROOT / "data/processed/weekly_area.parquet")
    results = read_json("outputs/forecast_scores.json")
    tables = {
        "areas": areas(backtest, weekly),
        "city": city(weekly),
        "forecasts": forecasts(backtest),
        "scores": scores(results),
        "gains": gains(results),
        "effects": effects(read_json("outputs/freeze_thaw_stats.json")),
        "weeks": pd.read_csv(ROOT / "outputs/sql/worst_weeks.csv"),
    }
    text = json.dumps({name: t.to_csv(index=False, lineterminator="\n") for name, t in tables.items()}, indent=1)
    (ROOT / "docs/data.js").write_text(f"window.POTHOLE_DATA = {text};\n", encoding="utf-8")
    print("Dashboard data written. Open docs/index.html in a browser.")


if __name__ == "__main__":
    main()
