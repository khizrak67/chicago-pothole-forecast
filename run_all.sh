#!/usr/bin/env bash
# Same as: python run_all.py
set -euo pipefail
cd "$(dirname "$0")"
python run_all.py "$@"
