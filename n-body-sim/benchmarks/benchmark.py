from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ARTIFACT_ROOT = ROOT / "build_artifacts"
MODULE_NAMES = {
    "pure": "nbody.sim_pure",
    "nuitka": "sim_nuitka_compiled",
    "cython": "nbody.sim_cython",
}


def artifact_path(label: str) -> Path:
    if label == "nuitka":
        base = ARTIFACT_ROOT / "nuitka"
        patterns = [
            "sim_nuitka_compiled*.so",
            "sim_nuitka_compiled*.dylib",
            "sim_nuitka_compiled*.pyd",
        ]
    elif label == "cython":
        base = ARTIFACT_ROOT / "cython" / "nbody"
        patterns = ["sim_cython*.so", "sim_cython*.dylib", "sim_cython*.pyd"]
    else:
        raise ValueError(f"unsupported compiled label: {label}")

    for pattern in patterns:
        matches = sorted(base.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"compiled artifact for {label} not found under {base}")


def load_module(label: str) -> tuple[ModuleType, Path | None]:
    module_name = MODULE_NAMES[label]
    if label == "pure":
        return importlib.import_module(module_name), None

    path = artifact_path(label)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not create module spec for {module_name} from {path}")

    sys.modules.pop(module_name, None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module, path


from nbody import sim_pure


class ResultRow(TypedDict):
    particles: int
    pure: float | None
    nuitka: float | None
    cython: float | None
    correctness: dict[str, bool]


class BenchmarkResults(TypedDict):
    metadata: dict[str, Any]
    import_errors: dict[str, str]
    loaded_from: dict[str, str]
    rows: list[ResultRow]


def run_steps(
    module: ModuleType, n_particles: int, n_steps: int, dt: float, seed: int
) -> tuple[float, np.ndarray, np.ndarray]:
    positions, velocities, masses = sim_pure.make_initial_state(
        n_particles=n_particles, seed=seed
    )

    run_positions = positions.copy()
    run_velocities = velocities.copy()
    start = time.perf_counter()
    for _ in range(n_steps):
        run_positions, run_velocities = module.step(
            run_positions,
            run_velocities,
            masses,
            dt=dt,
        )
    elapsed = time.perf_counter() - start
    return elapsed, run_positions, run_velocities


def benchmark(
    particle_counts: list[int], n_steps: int, dt: float, seed: int
) -> BenchmarkResults:
    modules: dict[str, ModuleType] = {}
    loaded_from: dict[str, str] = {}
    errors: dict[str, str] = {}

    for label in ["pure", "nuitka", "cython"]:
        try:
            module, artifact_path = load_module(label)
            modules[label] = module
            if artifact_path is not None:
                loaded_from[label] = str(artifact_path)
            else:
                module_file = getattr(module, "__file__", None)
                if module_file is None:
                    raise RuntimeError(f"module file missing for {label}")
                loaded_from[label] = str(Path(module_file).resolve())
        except Exception as exc:
            errors[label] = f"{type(exc).__name__}: {exc}"

    if "pure" not in modules:
        raise RuntimeError("pure implementation must always be importable")

    rows: list[ResultRow] = []
    for n_particles in particle_counts:
        row: ResultRow = {
            "particles": n_particles,
            "pure": None,
            "nuitka": None,
            "cython": None,
            "correctness": {"pure": True},
        }
        baseline_elapsed, baseline_positions, baseline_velocities = run_steps(
            modules["pure"],
            n_particles=n_particles,
            n_steps=n_steps,
            dt=dt,
            seed=seed,
        )
        row["pure"] = baseline_elapsed

        for label in ["nuitka", "cython"]:
            module = modules.get(label)
            if module is None:
                row["correctness"][label] = False
                continue

            elapsed, positions, velocities = run_steps(
                module,
                n_particles=n_particles,
                n_steps=n_steps,
                dt=dt,
                seed=seed,
            )
            row[label] = elapsed
            row["correctness"][label] = bool(
                np.allclose(positions, baseline_positions, atol=1e-8, rtol=1e-8)
                and np.allclose(velocities, baseline_velocities, atol=1e-8, rtol=1e-8)
            )
        rows.append(row)

    return {
        "metadata": {
            "particle_counts": particle_counts,
            "n_steps": n_steps,
            "dt": dt,
            "seed": seed,
        },
        "import_errors": errors,
        "loaded_from": loaded_from,
        "rows": rows,
    }


def format_seconds(value: float | None) -> str:
    if value is None:
        return "not built"
    return f"{value:.3f}s"


def print_table(results: BenchmarkResults) -> None:
    metadata = results["metadata"]
    print(f"N-Body benchmark ({metadata['n_steps']} steps, dt={metadata['dt']})")
    print("================================================")
    print(f"{'Particles':>10} | {'Pure':>10} | {'Nuitka':>10} | {'Cython':>10}")
    print("-----------|------------|------------|-----------")
    for row in results["rows"]:
        print(
            f"{row['particles']:>10} | {format_seconds(row['pure']):>10} | "
            f"{format_seconds(row['nuitka']):>10} | {format_seconds(row['cython']):>10}"
        )

    loaded_from = results.get("loaded_from", {})
    if loaded_from:
        print("\nLoaded artifacts:")
        for label in ["pure", "nuitka", "cython"]:
            path = loaded_from.get(label)
            if path:
                print(f"- {label}: {path}")

    import_errors = results["import_errors"]
    if import_errors:
        print("\nUnavailable implementations:")
        for label, error in import_errors.items():
            print(f"- {label}: {error}")


def save_chart(results: BenchmarkResults, path: Path) -> None:
    rows = results["rows"]
    particles = [row["particles"] for row in rows]
    labels = ["pure", "nuitka", "cython"]
    colors = {"pure": "#1f77b4", "nuitka": "#ff7f0e", "cython": "#2ca02c"}
    x = np.arange(len(particles), dtype=float)
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    for index, label in enumerate(labels):
        values = [row[label] if row[label] is not None else np.nan for row in rows]
        ax.bar(
            x + (index - 1) * width,
            values,
            width=width,
            label=label.title(),
            color=colors[label],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(value) for value in particles])
    ax.set_xlabel("Particles")
    ax.set_ylabel("Seconds")
    ax.set_title("N-Body benchmark")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def load_sample(path: Path) -> BenchmarkResults:
    return cast(BenchmarkResults, json.loads(path.read_text(encoding="utf-8")))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark pure Python, Nuitka, and Cython N-body implementations."
    )
    parser.add_argument(
        "--particle-counts",
        default="256,512,768",
        help="Comma-separated particle counts.",
    )
    parser.add_argument(
        "--steps", type=int, default=40, help="Integration steps per run."
    )
    parser.add_argument("--dt", type=float, default=0.01, help="Integration timestep.")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible initial conditions.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use a smaller benchmark configuration for live demos.",
    )
    parser.add_argument(
        "--chart",
        type=Path,
        default=ROOT / "output" / "benchmark.png",
        help="Where to save the chart image.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=ROOT / "output" / "latest_benchmark.json",
        help="Where to save JSON results.",
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Print the sample benchmark results instead of running code.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample_path = ROOT / "benchmarks" / "sample_results.json"

    if args.use_sample:
        results = load_sample(sample_path)
    else:
        if args.quick:
            particle_counts = [128, 256, 384]
            n_steps = 24
        else:
            particle_counts = [
                int(value) for value in args.particle_counts.split(",") if value
            ]
            n_steps = args.steps
        results = benchmark(
            particle_counts=particle_counts, n_steps=n_steps, dt=args.dt, seed=args.seed
        )
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print_table(results)
    save_chart(results, args.chart)
    print(f"\nChart saved to {args.chart}")
    if not args.use_sample:
        print(f"Results saved to {args.json}")


if __name__ == "__main__":
    main()
