"""Rebuild everything, then open the dashboard. Works on Windows, Mac and Linux.

python run_all.py                  download the data and run every step (about 5 to 10 minutes)
python run_all.py --skip-download  reuse the city data that is already in data/raw
"""
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["fetch_city", "weather", "build_table", "run_sql", "stats_freeze_thaw", "forecast", "build_dashboard"]


def main():
    for folder in ["data/raw", "data/processed", "outputs"]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    for step in STEPS:
        if step == "fetch_city" and "--skip-download" in sys.argv:
            continue
        print(f"\n--- {step} ---", flush=True)
        subprocess.run([sys.executable, str(ROOT / "src" / f"{step}.py")], check=True)
    webbrowser.open((ROOT / "docs/index.html").as_uri())


if __name__ == "__main__":
    main()
