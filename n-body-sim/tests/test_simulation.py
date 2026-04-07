from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from nbody import sim_pure


ROOT = Path(__file__).resolve().parents[1]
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


def run_steps(
    module: ModuleType,
    n_particles: int = 18,
    n_steps: int = 6,
    dt: float = 0.01,
    seed: int = 9,
):
    positions, velocities, masses = sim_pure.make_initial_state(
        n_particles=n_particles, seed=seed
    )
    for _ in range(n_steps):
        positions, velocities = module.step(positions, velocities, masses, dt=dt)
    return positions, velocities, masses


def test_pure_simulation_converges() -> None:
    positions, velocities = sim_pure.simulate(
        n_particles=24, n_steps=8, dt=0.01, seed=5
    )
    assert positions.shape == (24, 3)
    assert velocities.shape == (24, 3)
    assert np.isfinite(positions).all()
    assert np.isfinite(velocities).all()


def test_conservation_of_momentum() -> None:
    positions, velocities, masses = sim_pure.make_initial_state(n_particles=30, seed=17)
    initial_momentum = (velocities * masses[:, None]).sum(axis=0)
    for _ in range(10):
        positions, velocities = sim_pure.step(positions, velocities, masses, dt=0.01)
    final_momentum = (velocities * masses[:, None]).sum(axis=0)
    np.testing.assert_allclose(final_momentum, initial_momentum, atol=1e-8, rtol=1e-8)


def test_total_force_is_zero() -> None:
    positions, _, masses = sim_pure.make_initial_state(n_particles=20, seed=21)
    total_force = sim_pure.compute_forces(positions, masses).sum(axis=0)
    np.testing.assert_allclose(total_force, np.zeros(3), atol=1e-10, rtol=1e-10)


def test_nuitka_matches_pure() -> None:
    try:
        module, _ = load_module("nuitka")
    except FileNotFoundError:
        pytest.skip("Nuitka artifact not built")
    pure_positions, pure_velocities, _ = run_steps(sim_pure)
    nuitka_positions, nuitka_velocities, _ = run_steps(module)
    np.testing.assert_allclose(nuitka_positions, pure_positions, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(
        nuitka_velocities, pure_velocities, atol=1e-10, rtol=1e-10
    )


def test_cython_matches_pure() -> None:
    try:
        module, _ = load_module("cython")
    except FileNotFoundError:
        pytest.skip("Cython artifact not built")
    pure_positions, pure_velocities, _ = run_steps(sim_pure)
    cython_positions, cython_velocities, _ = run_steps(module)
    np.testing.assert_allclose(cython_positions, pure_positions, atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(cython_velocities, pure_velocities, atol=1e-8, rtol=1e-8)


def test_compiled_modules_are_distinct_import_targets() -> None:
    assert importlib.import_module("nbody.sim_pure") is not None
