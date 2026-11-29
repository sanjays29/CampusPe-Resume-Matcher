#!/usr/bin/env bash
# Reproduce everything from scratch (about 12-15 minutes on a laptop CPU). Windows users: python run_all.py
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-$(command -v python3 || command -v python)}"
"$PY" run_all.py
