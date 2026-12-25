#!/usr/bin/env bash
# Rebuild everything. The download takes about 5 minutes, the rest about 2.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw data/processed outputs
[ "${1:-}" = "--skip-download" ] || python src/fetch_city.py
python src/weather.py
python src/build_table.py
python src/run_sql.py
python src/stats_freeze_thaw.py
python src/forecast.py
