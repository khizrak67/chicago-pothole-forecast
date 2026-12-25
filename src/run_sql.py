"""Run every named query in sql/analysis.sql and save each result as a CSV in outputs/sql/."""
import json
import re
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    con = duckdb.connect()
    p = ROOT / "data/processed"
    con.execute(f"CREATE VIEW complaints AS SELECT * FROM '{p}/complaints_clean.parquet'")
    con.execute(f"CREATE VIEW weekly_area AS SELECT * FROM '{p}/weekly_area.parquet'")
    geo = json.loads((ROOT / "data/raw/community_areas.geojson").read_text())
    areas = pd.DataFrame([{"area": int(f["properties"]["area_numbe"]),
                           "sq_miles": float(f["properties"]["shape_area"]) / 5280**2} for f in geo["features"]])
    con.register("areas", areas)
    out = ROOT / "outputs/sql"
    out.mkdir(parents=True, exist_ok=True)
    text = (ROOT / "sql/analysis.sql").read_text()
    for name, sql in re.findall(r"-- name: (\w+)\n(.*?;)", text, re.S):
        df = con.execute(sql).df()
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.head(12).to_string(index=False)}")


if __name__ == "__main__":
    main()
