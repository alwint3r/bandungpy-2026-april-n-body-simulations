#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

printf '\n[1/4] Source comparison\n'
python "$ROOT/scripts/source_report.py"

printf '\n[2/4] Build status\n'
if compgen -G "$ROOT/build_artifacts/nuitka/sim_nuitka_compiled*.so" > /dev/null || compgen -G "$ROOT/build_artifacts/nuitka/sim_nuitka_compiled*.dylib" > /dev/null || compgen -G "$ROOT/build_artifacts/nuitka/sim_nuitka_compiled*.pyd" > /dev/null; then
  printf 'Nuitka artifact detected.\n'
else
  printf 'Nuitka artifact missing; talk demo will use sample benchmark data if needed.\n'
fi

if compgen -G "$ROOT/build_artifacts/cython/nbody_no_numpy/sim_cython*.so" > /dev/null || compgen -G "$ROOT/build_artifacts/cython/nbody_no_numpy/sim_cython*.dylib" > /dev/null || compgen -G "$ROOT/build_artifacts/cython/nbody_no_numpy/sim_cython*.pyd" > /dev/null; then
  printf 'Cython artifact detected.\n'
else
  printf 'Cython artifact missing; talk demo will use sample benchmark data if needed.\n'
fi

printf '\n[3/4] Benchmark\n'
if compgen -G "$ROOT/build_artifacts/nuitka/sim_nuitka_compiled*.so" > /dev/null || compgen -G "$ROOT/build_artifacts/nuitka/sim_nuitka_compiled*.dylib" > /dev/null || compgen -G "$ROOT/build_artifacts/nuitka/sim_nuitka_compiled*.pyd" > /dev/null; then
  if compgen -G "$ROOT/build_artifacts/cython/nbody_no_numpy/sim_cython*.so" > /dev/null || compgen -G "$ROOT/build_artifacts/cython/nbody_no_numpy/sim_cython*.dylib" > /dev/null || compgen -G "$ROOT/build_artifacts/cython/nbody_no_numpy/sim_cython*.pyd" > /dev/null; then
    python "$ROOT/benchmarks/benchmark.py" --quick --chart "$ROOT/output/talk_benchmark.png" --json "$ROOT/output/latest_benchmark.json"
  else
    python "$ROOT/benchmarks/benchmark.py" --use-sample --chart "$ROOT/output/talk_benchmark.png"
  fi
else
  python "$ROOT/benchmarks/benchmark.py" --use-sample --chart "$ROOT/output/talk_benchmark.png"
fi

printf '\n[4/4] Summary\n'
python "$ROOT/scripts/summarize_benchmark.py"

printf '\nTalk demo artifacts are in %s/output\n' "$ROOT"
