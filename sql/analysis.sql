-- Run with: python src/run_sql.py   (DuckDB; views `complaints`, `weekly_area`, `areas` are created by the script)

-- name: worst_weeks
-- The ten weeks with the most pothole complaints, with that week's weather.
SELECT week, SUM(complaints) AS complaints, MAX(freeze_thaw_days) AS freeze_thaw_days,
       ROUND(MAX(snow_in), 1) AS snow_in
FROM weekly_area GROUP BY week ORDER BY complaints DESC LIMIT 10;

-- name: worst_neighborhoods
-- Last five full years, total and per square mile, because large areas have more street.
SELECT w.area_name, SUM(w.complaints) AS complaints,
       ROUND(SUM(w.complaints) / 5.0 / MAX(a.sq_miles), 0) AS per_sq_mile_per_year,
       RANK() OVER (ORDER BY SUM(w.complaints) DESC) AS rank_total,
       RANK() OVER (ORDER BY SUM(w.complaints) / MAX(a.sq_miles) DESC) AS rank_density
FROM weekly_area w JOIN areas a USING (area)
WHERE week BETWEEN DATE '2021-01-01' AND DATE '2025-12-31'
GROUP BY w.area_name ORDER BY complaints DESC;

-- name: month_profile
-- Average complaints per week by calendar month.
SELECT month, ROUND(AVG(city), 0) AS avg_per_week
FROM (SELECT week, MONTH(week) AS month, SUM(complaints) AS city FROM weekly_area GROUP BY week)
GROUP BY month ORDER BY month;

-- name: yearly
SELECT YEAR(created) AS year, COUNT(*) AS complaints,
       ROUND(100.0 * AVG(CASE WHEN duplicate THEN 1 ELSE 0 END), 1) AS pct_duplicate
FROM complaints GROUP BY year ORDER BY year;

-- name: rising_areas
-- Areas whose share of the city's complaints grew most: 2023-2025 against 2014-2016.
WITH s AS (
  SELECT area_name,
         SUM(complaints) FILTER (YEAR(week) BETWEEN 2014 AND 2016) AS early,
         SUM(complaints) FILTER (YEAR(week) BETWEEN 2023 AND 2025) AS late
  FROM weekly_area GROUP BY area_name)
SELECT area_name, ROUND(100.0 * early / SUM(early) OVER (), 2) AS share_2014_16,
       ROUND(100.0 * late / SUM(late) OVER (), 2) AS share_2023_25,
       ROUND(100.0 * late / SUM(late) OVER () - 100.0 * early / SUM(early) OVER (), 2) AS change_points
FROM s ORDER BY change_points DESC LIMIT 10;
