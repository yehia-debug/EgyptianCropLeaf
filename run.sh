#!/bin/sh
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
echo "Checking requirements. The first run takes a few minutes..."
.venv/bin/python -m pip install -q -r requirements.txt
echo "When the address appears, open http://localhost:7860 in your browser."
.venv/bin/python -m src.app "$@"
