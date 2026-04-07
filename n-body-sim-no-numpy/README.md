# N-Body Simulation Demo Without NumPy

This project compares pure Python, Nuitka, and Cython on a CPU-heavy N-body simulation that intentionally avoids NumPy.

The point of this variant is different from `n-body-sim/`:

- `n-body-sim/` shows that Nuitka can compile unchanged NumPy code into a shared library, but its speed is limited by the fact that NumPy already runs the hot loops in native code.
- `n-body-sim-no-numpy/` keeps the hot loop in Python-managed scalar code so Nuitka has a better chance to improve runtime without requiring any rewrite.

## Project Layout

- `src/nbody_no_numpy/sim_pure.py`: pure Python scalar-loop implementation.
- `src/nbody_no_numpy/sim_nuitka.py`: identical source for Nuitka compilation.
- `src/nbody_no_numpy/sim_cython.pyx`: typed Cython rewrite.
- `benchmarks/benchmark.py`: benchmark runner.
- `scripts/source_report.py`: confirms the Nuitka source is identical.
- `scripts/talk_demo.sh`: talk-oriented end-to-end demo.
- Compiled artifacts are written under `build_artifacts/` instead of `src/`, and the benchmark/test harness loads them by explicit file path.
- The Nuitka build compiles a build-only file named `sim_nuitka_compiled.py`, so the benchmark never resolves the artifact through `nbody_no_numpy.sim_nuitka`.
- The benchmark writes PNG chart artifacts to `output/benchmark.png` and `output/talk_benchmark.png`.

## Quick Start

Run from `n-body-sim-no-numpy/`:

```bash
uv sync --extra build --extra dev --python 3.13
uv run --python 3.13 pytest -q
```

## Build Shared Libraries

```bash
uv run --python 3.13 bash scripts/build_nuitka.sh
uv run --python 3.13 bash scripts/build_cython.sh
```

## Run The Demo

```bash
uv run --python 3.13 python scripts/source_report.py
uv run --python 3.13 python benchmarks/benchmark.py --quick
uv run --python 3.13 bash scripts/talk_demo.sh
```

## Key Talking Points

- Nuitka still gets the no-rewrite story because `sim_nuitka.py` is identical to `sim_pure.py`.
- This workload keeps more time in Python-controlled loops, so Nuitka should have a better shot than in the NumPy-based demo.
- Cython still represents the explicit optimization path with typed fields and compiled loops.
