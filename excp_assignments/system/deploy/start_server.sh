#!/usr/bin/env bash
# Start the PulmoScan server on Linux / macOS (creates the virtual environment on first run).
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv; .venv/bin/pip install --upgrade pip; .venv/bin/pip install -r requirements-server.txt; }
[ -f ../../../respiratory-dashboard/frontend/dist/index.html ] || (cd ../../../respiratory-dashboard/frontend && npm install --no-audit --no-fund && npm run build)
exec .venv/bin/python run_server.py
