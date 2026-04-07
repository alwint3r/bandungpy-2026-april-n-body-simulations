from __future__ import annotations

import numpy as np

DEFAULT_G = 1.0
DEFAULT_SOFTENING = 0.05


def compute_forces(
    positions: np.ndarray,
    masses: np.ndarray,
    G: float = DEFAULT_G,
    softening: float = DEFAULT_SOFTENING,
) -> np.ndarray:
    """Compute the gravitational force vector on each particle."""
    positions = np.asarray(positions, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (n_particles, 3)")
    if masses.ndim != 1 or masses.shape[0] != positions.shape[0]:
        raise ValueError("masses must have shape (n_particles,)")

    displacement = positions[np.newaxis, :, :] - positions[:, np.newaxis, :]
    distance_sq = np.sum(displacement * displacement, axis=2) + softening * softening
    np.fill_diagonal(distance_sq, np.inf)

    inverse_distance_cubed = distance_sq**-1.5
    mass_products = masses[:, np.newaxis] * masses[np.newaxis, :]
    pairwise_forces = (
        G
        * displacement
        * inverse_distance_cubed[:, :, np.newaxis]
        * mass_products[:, :, np.newaxis]
    )
    return pairwise_forces.sum(axis=1)


def step(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    dt: float,
    G: float = DEFAULT_G,
    softening: float = DEFAULT_SOFTENING,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance the system by one Velocity Verlet integration step."""
    positions = np.asarray(positions, dtype=np.float64)
    velocities = np.asarray(velocities, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)

    if velocities.shape != positions.shape:
        raise ValueError("velocities must match positions shape")

    accelerations = (
        compute_forces(positions, masses, G=G, softening=softening) / masses[:, None]
    )
    new_positions = positions + velocities * dt + 0.5 * accelerations * dt * dt
    new_accelerations = (
        compute_forces(new_positions, masses, G=G, softening=softening)
        / masses[:, None]
    )
    new_velocities = velocities + 0.5 * (accelerations + new_accelerations) * dt
    return new_positions, new_velocities


def make_initial_state(
    n_particles: int,
    seed: int = 42,
    position_scale: float = 1.0,
    velocity_scale: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a stable random initial state in normalized units."""
    rng = np.random.default_rng(seed)
    masses = rng.uniform(0.5, 2.0, size=n_particles).astype(np.float64)
    positions = rng.normal(0.0, position_scale, size=(n_particles, 3)).astype(
        np.float64
    )
    velocities = rng.normal(0.0, velocity_scale, size=(n_particles, 3)).astype(
        np.float64
    )

    total_mass = masses.sum()
    center_of_mass = (positions * masses[:, None]).sum(axis=0) / total_mass
    total_momentum = (velocities * masses[:, None]).sum(axis=0)

    positions -= center_of_mass
    velocities -= total_momentum / total_mass
    return positions, velocities, masses


def simulate(
    n_particles: int,
    n_steps: int,
    dt: float,
    G: float = DEFAULT_G,
    seed: int = 42,
    softening: float = DEFAULT_SOFTENING,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the simulation from a generated initial state."""
    positions, velocities, masses = make_initial_state(
        n_particles=n_particles, seed=seed
    )
    for _ in range(n_steps):
        positions, velocities = step(
            positions,
            velocities,
            masses,
            dt=dt,
            G=G,
            softening=softening,
        )
    return positions, velocities


def simulate_trajectory(
    n_particles: int,
    n_steps: int,
    dt: float,
    G: float = DEFAULT_G,
    seed: int = 42,
    softening: float = DEFAULT_SOFTENING,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the simulation and return every particle position for plotting."""
    positions, velocities, masses = make_initial_state(
        n_particles=n_particles, seed=seed
    )
    history = np.empty((n_steps + 1, n_particles, 3), dtype=np.float64)
    history[0] = positions

    for index in range(1, n_steps + 1):
        positions, velocities = step(
            positions,
            velocities,
            masses,
            dt=dt,
            G=G,
            softening=softening,
        )
        history[index] = positions

    return history, velocities, masses


__all__ = [
    "DEFAULT_G",
    "DEFAULT_SOFTENING",
    "compute_forces",
    "make_initial_state",
    "simulate",
    "simulate_trajectory",
    "step",
]
