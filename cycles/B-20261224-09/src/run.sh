#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 src/machine.py "$1" "$2"
python3 src/bench.py "$1" "$2"
python3 src/pause.py "$1" "$2"
