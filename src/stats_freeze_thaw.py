"""Does each extra freeze-thaw day raise pothole complaints, and by how much?

Citywide weekly counts, negative binomial regression, with month and winter-season effects so that
the comparison is between milder and harsher weeks in the same season, not between winter and summer.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
LAGS = range(0, 9)
GAP = ("2018-12-17", "2019-02-03")  # 311 system changeover: counts are implausibly low


def city_table(col="complaints") -> pd.DataFrame:
    t = pd.read_parquet(ROOT / "data/processed/weekly_area.parquet")
    y = t.groupby("week")[col].sum()
    w = pd.read_csv(ROOT / "data/processed/weather_weekly.csv", parse_dates=["week"]).set_index("week")
    w = w[w["days_observed"] == 7]
    d = w.join(y.rename("y"))
    d["temp"] = (d["tmin_mean"] + d["tmax_mean"]) / 2
    return d


def design(d, months=None, season=True, temp=True, leads=0):
    X = pd.DataFrame(index=d.index)
    for k in LAGS:
        X[f"ft_{k}"] = d["freeze_thaw_days"].shift(k)
    for k in range(1, leads + 1):
        X[f"lead_{k}"] = d["freeze_thaw_days"].shift(-k)
    X["snow_0_3"] = d["snow_in"].rolling(4).sum()
    X["snow_4_8"] = d["snow_in"].shift(4).rolling(5).sum()
    X["precip_0_3"] = d["precip_in"].rolling(4).sum()
    if temp:
        X["temp_0_3"] = d["temp"].rolling(4).mean()
        X["temp_4_8"] = d["temp"].shift(4).rolling(5).mean()
    X = X.join(pd.get_dummies(d.index.month, prefix="m", drop_first=True, dtype=float).set_index(d.index))
    if season:
        s = np.where(d.index.month >= 7, d.index.year, d.index.year - 1)
        X = X.join(pd.get_dummies(s, prefix="season", drop_first=True, dtype=float).set_index(d.index))
    X = sm.add_constant(X)
    keep = d["y"].notna() & X.notna().all(axis=1) & (d.index >= "2011-07-01")
    keep &= ~((d.index >= GAP[0]) & (d.index <= GAP[1]))
    if months:
        keep &= d.index.month.isin(months)
    X = X[keep]
    seasons = [c for c in X.columns if c.startswith("season_") and X[c].abs().sum() > 0]
    X = X.drop(columns=seasons[:1])  # one season is the reference
    return d.loc[keep, "y"], X.loc[:, X.abs().sum() > 0]


def fit(y, X):
    # Dispersion by method of moments from a Poisson fit, then the negative binomial with autocorrelation-robust errors.
    mu = sm.GLM(y, X, family=sm.families.Poisson()).fit().mu
    alpha = float((((y - mu) ** 2 - mu) / mu**2).mean())
    return sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 8})


def poisson(y, X):
    return sm.GLM(y, X, family=sm.families.Poisson()).fit(cov_type="HAC", cov_kwds={"maxlags": 8})


def effect(m, col, unit):
    b, (lo, hi) = m.params[col] * unit, sorted(m.conf_int().loc[col] * unit)
    return {"pct": 100 * np.expm1(b), "lo": 100 * np.expm1(lo), "hi": 100 * np.expm1(hi), "p": float(m.pvalues[col])}


def total(m, prefix="ft_"):
    v = np.array([1.0 if c.startswith(prefix) else 0.0 for c in m.params.index])
    t = m.t_test(v)
    lo, hi = t.conf_int()[0]
    return {"pct": 100 * np.expm1(t.effect.item()), "lo": 100 * np.expm1(lo), "hi": 100 * np.expm1(hi),
            "p": float(t.pvalue)}


def main():
    d = city_table()
    out = {}
    y, X = design(d)
    m = fit(y, X)
    out["main"] = {**total(m), "n_weeks": len(y)}
    out["by_lag"] = [
        {"lag": k, "pct": 100 * np.expm1(m.params[f"ft_{k}"]),
         "lo": 100 * np.expm1(m.conf_int().loc[f"ft_{k}", 0]), "hi": 100 * np.expm1(m.conf_int().loc[f"ft_{k}", 1])}
        for k in LAGS]
    checks = {
        "Unique complaints only (no duplicates)": (design(city_table("unique_complaints")), "ft_"),
        "December to May only": (design(d, months=[12, 1, 2, 3, 4, 5]), "ft_"),
        "No temperature controls": (design(d, temp=False), "ft_"),
        "No season effects": (design(d, season=False), "ft_"),
        "Placebo: freeze-thaw days in the NEXT two weeks": (design(d, leads=2), "lead_"),
    }
    out["checks"] = {name: total(fit(*yx), pre) for name, (yx, pre) in checks.items()}
    out["checks"]["Poisson instead of negative binomial"] = total(poisson(y, X))
    # What a simple analysis would say: freeze-thaw days only, no allowance for time of year.
    out["naive_no_controls"] = total(fit(y, X[["const"] + [f"ft_{k}" for k in LAGS]]))
    out["drivers"] = {
        "10F colder, 4 to 8 weeks earlier": effect(m, "temp_4_8", -10),
        "10F colder, last 4 weeks": effect(m, "temp_0_3", -10),
        "1 inch more precipitation, last 4 weeks": effect(m, "precip_0_3", 1),
        "1 inch more snow, 4 to 8 weeks earlier": effect(m, "snow_4_8", 1),
        "1 inch more snow, last 4 weeks": effect(m, "snow_0_3", 1),
    }
    out["raw_correlation"] = float(np.corrcoef(y, X["ft_0"])[0, 1])
    (ROOT / "outputs/freeze_thaw_stats.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
