#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/build_artifacts/cython"

cd "$ROOT"
mkdir -p "$OUT"
python "$ROOT/setup_cython.py" build_ext --build-lib "$OUT"

printf 'Cython build complete.\n'
