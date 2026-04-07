from __future__ import annotations

import importlib
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest

from nbody_no_numpy import sim_pure


ROOT = Path(__file__).resolve().parents[1]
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


def run_steps(
    module: ModuleType,
    n_bodies: int = 20,
    n_steps: int = 8,
    dt: float = 0.01,
    seed: int = 7,
):
    bodies = module.make_initial_state(n_bodies=n_bodies, seed=seed)
    for _ in range(n_steps):
        bodies = module.step(bodies, dt=dt)
    return bodies


def states(
    module: ModuleType, bodies: list[object]
) -> list[tuple[float, float, float, float, float, float, float]]:
    return [module.body_state(body) for body in bodies]


def states_close(
    left: list[tuple[float, float, float, float, float, float, float]],
    right: list[tuple[float, float, float, float, float, float, float]],
    tolerance: float = 1e-12,
) -> bool:
    if len(left) != len(right):
        return False
    for left_body, right_body in zip(left, right, strict=True):
        for left_value, right_value in zip(left_body, right_body, strict=True):
            if not math.isclose(
                left_value, right_value, rel_tol=tolerance, abs_tol=tolerance
            ):
                return False
    return True


def test_initial_state_is_deterministic() -> None:
    left = states(sim_pure, sim_pure.make_initial_state(10, seed=13))
    right = states(sim_pure, sim_pure.make_initial_state(10, seed=13))
    assert left == right


def test_pure_simulation_runs() -> None:
    bodies = sim_pure.simulate(n_bodies=16, n_steps=5, dt=0.01, seed=11)
    assert len(bodies) == 16
    assert all(body.mass > 0.0 for body in bodies)


def test_momentum_is_conserved_approximately() -> None:
    initial = sim_pure.make_initial_state(18, seed=19)
    initial_momentum = sim_pure.total_momentum(initial)
    current = initial
    for _ in range(10):
        current = sim_pure.step(current, dt=0.01)
    final_momentum = sim_pure.total_momentum(current)
    for left, right in zip(initial_momentum, final_momentum, strict=True):
        assert abs(left - right) <= 1e-9


def test_nuitka_matches_pure() -> None:
    try:
        module, _ = load_module("nuitka")
    except FileNotFoundError:
        pytest.skip("Nuitka artifact not built")
    assert states_close(
        states(module, run_steps(module)), states(sim_pure, run_steps(sim_pure))
    )


def test_cython_matches_pure() -> None:
    try:
        module, _ = load_module("cython")
    except FileNotFoundError:
        pytest.skip("Cython artifact not built")
    assert states_close(
        states(module, run_steps(module)), states(sim_pure, run_steps(sim_pure))
    )


def test_import_targets_exist() -> None:
    assert importlib.import_module("nbody_no_numpy.sim_pure") is not None
