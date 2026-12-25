# Forecasting Chicago pothole complaints

How many pothole complaints will each Chicago community area get next week, and why?

I joined 991,236 city 311 requests (2011 to 2026) with daily O'Hare weather and compared three models with simple rules.

**Dashboard:** download the code and open `docs/index.html` in a browser to click around the map and see any neighborhood's forecast. There's also a [PDF version](chicago-pothole-dashboard.pdf).

## What I found

- **Forecast.** On 2022 to 2026 data the models had not seen, XGBoost misses by 5.85 complaints per area per week. The best simple rule (average of the last 4 weeks) misses by 6.59. That is 11.2% lower error (95% range 8.7% to 14.2%).
- **Model choice.** Linear regression (5.87) and random forest (5.91) do as well as XGBoost. The differences between them are too small to call.
- **Freeze-thaw days.** Counted alone, they look strong: one more in each of the past nine weeks goes with 26% more complaints. Compare similar weeks of the season, with the same cold and rain, and the effect is -2% (95% range -10% to +6%), so not distinguishable from zero.
- **What does move complaints.** A spell 10°F colder 4 to 8 weeks earlier goes with 19% more complaints (9% to 28%). Each extra inch of rain or melted snow in the last 4 weeks goes with 6% more (3% to 8%).
- **Where and when.** Near West Side has the most complaints (about 1,770 a year, 2021 to 2025). The worst week began February 24, 2014, with 7,463.

| Method | Average miss | January to April | Citywide total off by |
|---|---|---|---|
| XGBoost | 5.85 | 9.02 | 17% |
| Linear regression | 5.87 | 8.95 | 17% |
| Random forest | 5.91 | 9.04 | 17% |
| Average of last 4 weeks | 6.59 | 9.80 | 21% |
| Last week's count | 7.20 | 10.85 | 18% |
| Same week last year | 9.19 | 14.40 | 38% |

## How the test is fair

- Every input is known by the Sunday before the forecast week. No future weather is used.
- Models are retrained each January on earlier years only, then scored on that year.
- The error ranges resample 8-week blocks, because neighboring weeks are alike.

## Data

| Input | Source | Note |
|---|---|---|
| Complaints | Chicago Data Portal `v6vf-nfxy` (from Dec 2018) and `7as2-ds3y` (before) | Includes duplicates, since each is a request to handle |
| Weather | NOAA GHCN-Daily, O'Hare, gaps filled from Midway | Freeze-thaw day: low under 32°F and high above it |
| Salt | Not published weekly by the city | Stand-in: days with snow, or precipitation with a low at or below 32°F |
| Road age | Not published by the city | Stand-in: share of blocks resurfaced in the last 3 years, from `ndbz-vy4e` |

## Limits

- 311 counts measure reports, not potholes. Some areas report more readily than others.
- Counts from December 17, 2018 to February 3, 2019 look too low because the city changed its 311 system, so that stretch is left out of the regression and the models.
- XGBoost forecasts run about 7% low in total. Linear regression is about 2% low.
- The regression shows patterns that go together. It does not prove cause.
- The road age stand-in did not improve the forecast (0.1%).

## Run it

The dashboard needs nothing installed. To rebuild everything from the raw data:

```
pip install -r requirements.txt
python run_all.py
```

The download takes about 5 minutes and the rest about 2. The dashboard opens when it finishes.

`sql/analysis.sql` holds the analyst queries, `src/stats_freeze_thaw.py` the regression, `src/forecast.py` the models, and `src/build_dashboard.py` fills in the dashboard data.
