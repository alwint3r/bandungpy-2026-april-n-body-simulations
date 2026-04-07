# N-Body Simulation Demo: Nuitka vs Cython

This project is a talk-friendly demo that compares two ways to build a shared library from Python code that depends heavily on `numpy` and spends most of its time doing CPU-bound work.

The demo uses an N-body gravitational simulation because it is easy to explain, uses dense numeric kernels, and clearly shows the trade-off:

- `src/nbody/sim_pure.py` is the clean NumPy baseline.
- `src/nbody/sim_nuitka.py` is byte-for-byte identical to the pure version, so Nuitka gets a fair “no rewrite” story.
- `src/nbody/sim_cython.pyx` rewrites the same kernel with typed arrays, memoryviews, explicit loops, and `nogil` sections.

## Project Layout

- `src/nbody/sim_pure.py`: pure Python/NumPy implementation.
- `src/nbody/sim_nuitka.py`: source used for Nuitka compilation.
- `src/nbody/sim_cython.pyx`: Cython rewrite of the same algorithm.
- `benchmarks/benchmark.py`: benchmark runner and chart generator.
- `scripts/visualize.py`: trajectory snapshot and GIF generator.
- `scripts/source_report.py`: quick source comparison for the talk.
- `scripts/talk_demo.sh`: end-to-end presentation flow.
- Compiled artifacts are written under `build_artifacts/` and loaded by explicit file path in the benchmark/test harness.
- The Nuitka build compiles a build-only file named `sim_nuitka_compiled.py`, so the benchmark never resolves the compiled artifact through `nbody.sim_nuitka`.

## Quick Start

Run from `n-body-sim/`.

1. Sync the project environment with `uv`.
2. Install the build and development dependencies.
3. Run the tests through `uv run`.

```bash
uv sync --extra build --extra dev --python 3.13
uv run --python 3.13 pytest -q
```

## Build Shared Libraries

Nuitka compiles the unchanged Python source:

```bash
uv run --python 3.13 bash scripts/build_nuitka.sh
```

Cython compiles the rewritten `.pyx` source:

```bash
uv run --python 3.13 bash scripts/build_cython.sh
```

## Run The Demo

Compare the source files:

```bash
uv run --python 3.13 python scripts/source_report.py
```

Run a quick benchmark:

```bash
uv run --python 3.13 python benchmarks/benchmark.py --quick
```

Generate benchmark artifacts and a visualization for the talk:

```bash
uv run --python 3.13 bash scripts/talk_demo.sh
```

## Key Talking Points

- Nuitka gets you a compiled import target without changing the NumPy code.
- Cython can be faster, but you pay for it with a second implementation.
- The benchmark validates correctness against the pure Python baseline.
- The visualization helps the audience connect the numeric kernel to something visible.
