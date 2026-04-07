#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/build_artifacts/nuitka"
SRC_OUT="$ROOT/build_artifacts/nuitka_src"

cd "$ROOT"
mkdir -p "$OUT"
mkdir -p "$SRC_OUT"
cp "$ROOT/src/nbody_no_numpy/sim_nuitka.py" "$SRC_OUT/sim_nuitka_compiled.py"
CCFLAGS="-O3" python -m nuitka \
  --module \
	--lto=yes \
  --output-dir="$OUT" \
	--disable-cache=all \
  "$SRC_OUT/sim_nuitka_compiled.py"

printf 'Nuitka build complete.\n'
