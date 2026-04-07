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
    "pure": "nbody_no_numpy.sim_pure",
    "nuitka": "sim_nuitka_compiled",
    "cython": "nbody_no_numpy.sim_cython",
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
        base = ARTIFACT_ROOT / "cython" / "nbody_no_numpy"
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


class ResultRow(TypedDict):
    bodies: int
    pure: float | None
    nuitka: float | None
    cython: float | None
    correctness: dict[str, bool]


class BenchmarkResults(TypedDict):
    metadata: dict[str, Any]
    import_errors: dict[str, str]
    loaded_from: dict[str, str]
    rows: list[ResultRow]


def body_states(module: Any, bodies: list[object]) -> list[list[float]]:
    return [list(module.body_state(body)) for body in bodies]


def momentum_close(
    left: list[float], right: list[float], tolerance: float = 1e-9
) -> bool:
    return all(abs(a - b) <= tolerance for a, b in zip(left, right, strict=True))


def states_close(
    left: list[list[float]], right: list[list[float]], tolerance: float = 1e-9
) -> bool:
    if len(left) != len(right):
        return False
    for left_body, right_body in zip(left, right, strict=True):
        for left_value, right_value in zip(left_body, right_body, strict=True):
            if abs(left_value - right_value) > tolerance:
                return False
    return True


def run_steps(
    module: Any, n_bodies: int, n_steps: int, dt: float, seed: int
) -> tuple[float, list[object], list[float]]:
    bodies = module.make_initial_state(n_bodies=n_bodies, seed=seed)
    current = module.clone_bodies(bodies)
    start = time.perf_counter()
    for _ in range(n_steps):
        current = module.step(current, dt=dt)
    elapsed = time.perf_counter() - start
    return elapsed, current, list(module.total_momentum(current))


def benchmark(
    body_counts: list[int], n_steps: int, dt: float, seed: int
) -> BenchmarkResults:
    modules: dict[str, Any] = {}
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
    rows: list[ResultRow] = []
    for n_bodies in body_counts:
        row: ResultRow = {
            "bodies": n_bodies,
            "pure": None,
            "nuitka": None,
            "cython": None,
            "correctness": {"pure": True},
        }

        pure_module = modules.get("pure")
        if pure_module is None:
            rows.append(row)
            continue

        baseline_elapsed, baseline_bodies, baseline_momentum = run_steps(
            pure_module, n_bodies=n_bodies, n_steps=n_steps, dt=dt, seed=seed
        )
        baseline_states = body_states(pure_module, baseline_bodies)
        row["pure"] = baseline_elapsed

        for label in ["nuitka", "cython"]:
            module = modules.get(label)
            if module is None:
                row["correctness"][label] = False
                continue
            elapsed, bodies, momentum = run_steps(
                module, n_bodies=n_bodies, n_steps=n_steps, dt=dt, seed=seed
            )
            row[label] = elapsed
            row["correctness"][label] = states_close(
                body_states(module, bodies), baseline_states
            ) and momentum_close(momentum, baseline_momentum)
        rows.append(row)

    return {
        "metadata": {
            "body_counts": body_counts,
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
    print(
        f"N-Body benchmark without NumPy ({metadata['n_steps']} steps, dt={metadata['dt']})"
    )
    print("===============================================================")
    print(f"{'Bodies':>8} | {'Pure':>10} | {'Nuitka':>10} | {'Cython':>10}")
    print("---------|------------|------------|-----------")
    for row in results["rows"]:
        print(
            f"{row['bodies']:>8} | {format_seconds(row['pure']):>10} | "
            f"{format_seconds(row['nuitka']):>10} | {format_seconds(row['cython']):>10}"
        )

    loaded_from = results.get("loaded_from", {})
    if loaded_from:
        print("\nLoaded artifacts:")
        for label in ["pure", "nuitka", "cython"]:
            path = loaded_from.get(label)
            if path:
                print(f"- {label}: {path}")

    if results["import_errors"]:
        print("\nUnavailable implementations:")
        for label, error in results["import_errors"].items():
            print(f"- {label}: {error}")


def save_chart(results: BenchmarkResults, path: Path) -> None:
    rows = results["rows"]
    bodies = [row["bodies"] for row in rows]
    labels = ["pure", "nuitka", "cython"]
    colors = {"pure": "#1f77b4", "nuitka": "#ff7f0e", "cython": "#2ca02c"}
    x = np.arange(len(bodies), dtype=float)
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
    ax.set_xticklabels([str(value) for value in bodies])
    ax.set_xlabel("Bodies")
    ax.set_ylabel("Seconds")
    ax.set_title("N-Body benchmark without NumPy")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark no-NumPy N-body implementations."
    )
    parser.add_argument(
        "--body-counts", default="150,250,350", help="Comma-separated body counts."
    )
    parser.add_argument(
        "--steps", type=int, default=25, help="Integration steps per run."
    )
    parser.add_argument("--dt", type=float, default=0.01, help="Integration timestep.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--quick", action="store_true", help="Use a smaller live-demo configuration."
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=ROOT / "output" / "latest_benchmark.json",
        help="Where to save JSON results.",
    )
    parser.add_argument(
        "--chart",
        type=Path,
        default=ROOT / "output" / "benchmark.png",
        help="Where to save the chart image.",
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Print sample results instead of benchmarking live.",
    )
    return parser.parse_args()


def load_sample(path: Path) -> BenchmarkResults:
    return cast(BenchmarkResults, json.loads(path.read_text(encoding="utf-8")))


def main() -> None:
    args = parse_args()
    sample_path = ROOT / "benchmarks" / "sample_results.json"

    if args.use_sample:
        results = load_sample(sample_path)
    else:
        if args.quick:
            body_counts = [120, 180, 240]
            n_steps = 18
        else:
            body_counts = [int(value) for value in args.body_counts.split(",") if value]
            n_steps = args.steps
        results = benchmark(
            body_counts=body_counts, n_steps=n_steps, dt=args.dt, seed=args.seed
        )
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print_table(results)
    save_chart(results, args.chart)
    print(f"\nChart saved to {args.chart}")
    if not args.use_sample:
        print(f"\nResults saved to {args.json}")


if __name__ == "__main__":
    main()
