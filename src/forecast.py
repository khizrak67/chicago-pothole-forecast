"""Forecast next week's complaints in each community area; compare models with simple baselines.

Every feature is known by Sunday night before the forecast week. Models are refitted each January on
the past only, then scored on that year.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
TRAIN_START, TEST_YEARS = "2014-01-01", [2022, 2023, 2024, 2025, 2026]
GAP = ("2018-12-17", "2019-02-03")


def features() -> tuple[pd.DataFrame, list[str]]:
    t = pd.read_parquet(ROOT / "data/processed/weekly_area.parquet").sort_values(["area", "week"])
    g = t.groupby("area")["complaints"]
    f = t[["area", "area_name", "week", "complaints"]].copy()
    for k in [1, 2, 3, 4, 8, 52]:
        f[f"lag_{k}"] = g.shift(k)
    f["mean_4"] = g.transform(lambda s: s.shift(1).rolling(4).mean())
    f["mean_12"] = g.transform(lambda s: s.shift(1).rolling(12).mean())
    f["mean_52"] = g.transform(lambda s: s.shift(1).rolling(52).mean())
    f["same_season"] = g.transform(lambda s: s.shift(51).rolling(3).mean())  # weeks 51-53 ago
    city = t.groupby("week")["complaints"].sum()
    f["city_lag_1"] = f["week"].map(city.shift(1))
    f["city_mean_4"] = f["week"].map(city.shift(1).rolling(4).mean())
    w = pd.read_csv(ROOT / "data/processed/weather_weekly.csv", parse_dates=["week"]).set_index("week")
    w.loc[w["days_observed"] < 7] = np.nan
    w["temp"] = (w["tmin_mean"] + w["tmax_mean"]) / 2
    wx = pd.DataFrame(index=w.index)
    for c in ["freeze_thaw_days", "salting_days", "snow_in", "precip_in", "temp"]:
        wx[f"{c}_lag1"] = w[c].shift(1)
        wx[f"{c}_lag2"] = w[c].shift(2)
        wx[f"{c}_sum8"] = w[c].shift(1).rolling(8).sum()
    f = f.merge(wx.reset_index(), on="week", how="left")
    f["resurfaced_3y"] = t.groupby("area")["resurfaced_3y"].shift(1).to_numpy()
    doy = f["week"].dt.dayofyear
    f["sin1"], f["cos1"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    f["sin2"], f["cos2"] = np.sin(4 * np.pi * doy / 365.25), np.cos(4 * np.pi * doy / 365.25)
    cols = [c for c in f.columns if c not in ("area", "area_name", "week", "complaints")]
    return f, cols


class LogLinear:
    """Linear regression on log counts, with a smearing factor so that totals are not biased low."""
    def __init__(self, cols):
        self.cols = cols
        self.logs = [c for c in cols if c.startswith(("lag_", "mean_", "city_", "same_"))]

    def _x(self, f):
        x = f[self.cols + ["area"]].copy()
        x[self.logs] = np.log1p(x[self.logs])
        return x

    def fit(self, f, y):
        self.m = make_pipeline(
            make_column_transformer((OneHotEncoder(), ["area"]), (StandardScaler(), self.cols)),
            RidgeCV(alphas=[0.1, 1, 10, 100])).fit(self._x(f), np.log1p(y))
        self.smear = np.mean(y + 1) / np.mean(np.exp(self.m.predict(self._x(f))))
        return self

    def predict(self, f):
        return np.clip(np.exp(self.m.predict(self._x(f))) * self.smear - 1, 0, None)


class Trees:
    def __init__(self, cols, est):
        self.cols, self.est = cols, est

    def fit(self, f, y):
        self.est.fit(f[self.cols].to_numpy(), y)
        return self

    def predict(self, f):
        return np.clip(self.est.predict(f[self.cols].to_numpy()), 0, None)


def make_models(cols):
    return {
        "Linear regression": LogLinear(cols),
        "Random forest": Trees(cols, RandomForestRegressor(
            200, min_samples_leaf=10, max_features=0.4, n_jobs=4, random_state=0)),
        "XGBoost": Trees(cols, XGBRegressor(
            objective="count:poisson", n_estimators=400, learning_rate=0.03, max_depth=5, min_child_weight=20,
            subsample=0.8, colsample_bytree=0.6, n_jobs=4, random_state=0)),
    }


BASELINES = {"Same week last year": "lag_52", "Last week's count": "lag_1", "Average of last 4 weeks": "mean_4"}


def score(p: pd.DataFrame, names) -> pd.DataFrame:
    winter = p["week"].dt.month.isin([1, 2, 3, 4])
    rows = []
    for n in names:
        e = (p[n] - p["complaints"])
        cw = p.groupby("week")[[n, "complaints"]].sum()
        rows.append({"model": n, "MAE": e.abs().mean(), "RMSE": np.sqrt((e**2).mean()),
                     "WAPE": e.abs().sum() / p["complaints"].sum(), "bias": e.sum() / p["complaints"].sum(),
                     "MAE_jan_apr": e[winter].abs().mean(),
                     "city_WAPE": (cw[n] - cw["complaints"]).abs().sum() / cw["complaints"].sum()})
    return pd.DataFrame(rows)


def main():
    f, cols = features()
    f = f[(f["week"] >= TRAIN_START) & f[cols].notna().all(axis=1)]
    f = f[~f["week"].between(*GAP)]
    no_weather = [c for c in cols if not c.startswith(("freeze", "salting", "snow", "precip", "temp"))]
    no_road = [c for c in cols if c != "resurfaced_3y"]
    preds, imp = [], None
    for year in TEST_YEARS:
        tr, te = f[f["week"] < f"{year}-01-01"], f[f["week"].dt.year == year].copy()
        y = tr["complaints"].to_numpy(float)
        for name, m in make_models(cols).items():
            te[name] = m.fit(tr, y).predict(te)
            if name == "XGBoost":
                imp = pd.Series(m.est.feature_importances_, cols)
        te["XGBoost, no weather"] = make_models(no_weather)["XGBoost"].fit(tr, y).predict(te)
        te["XGBoost, no road age"] = make_models(no_road)["XGBoost"].fit(tr, y).predict(te)
        for n, c in BASELINES.items():
            te[n] = te[c]
        preds.append(te)
        print(year, "done", flush=True)
    p = pd.concat(preds)
    main_names = list(BASELINES) + ["Linear regression", "Random forest", "XGBoost"]
    s = score(p, main_names + ["XGBoost, no weather", "XGBoost, no road age"])
    print(s.round(3).to_string())
    by_year = {y: score(q, main_names).set_index("model")["MAE"].round(3).to_dict()
               for y, q in p.groupby(p["week"].dt.year)}
    print(pd.DataFrame(by_year).to_string())
    # Uncertainty: resample whole weeks in 8-week blocks, because errors within a week move together.
    rng = np.random.default_rng(0)
    wk = p.assign(**{n: (p[n] - p["complaints"]).abs() for n in s["model"]}).groupby("week")[list(s["model"])].mean()
    best_base = s[s["model"].isin(BASELINES)].set_index("model")["MAE"].idxmin()
    ci, B = {}, 8
    starts = rng.integers(0, len(wk) - B + 1, (2000, len(wk) // B))
    idx = (starts[:, :, None] + np.arange(B)).reshape(2000, -1)
    pairs = [(n, best_base) for n in ["Linear regression", "Random forest", "XGBoost"]]
    pairs += [("XGBoost", "Linear regression"), ("XGBoost", "Random forest"),
              ("XGBoost", "XGBoost, no weather"), ("XGBoost", "XGBoost, no road age")]
    for a, b in pairs:
        va, vb = wk[a].to_numpy()[idx].mean(1), wk[b].to_numpy()[idx].mean(1)
        r = 100 * (1 - va / vb)
        ci[f"{a} vs {b}"] = [100 * (1 - wk[a].mean() / wk[b].mean()), *np.percentile(r, [2.5, 97.5])]
    for k, v in ci.items():
        print(f"{k}: error {v[0]:.1f}% lower (95% CI {v[1]:.1f} to {v[2]:.1f})")
    print(imp.sort_values(ascending=False).head(12))
    p[["area", "area_name", "week", "complaints"] + main_names].to_parquet(ROOT / "outputs/backtest.parquet")
    (ROOT / "outputs/forecast_scores.json").write_text(json.dumps({
        "scores": s.to_dict("records"), "mae_by_year": by_year, "improvement_pct": ci, "best_baseline": best_base,
        "test_weeks": int(p["week"].nunique()), "test_start": str(p["week"].min().date()),
        "test_end": str(p["week"].max().date()), "importance": imp.sort_values(ascending=False).head(12).to_dict()},
        indent=2, default=float))


if __name__ == "__main__":
    main()
