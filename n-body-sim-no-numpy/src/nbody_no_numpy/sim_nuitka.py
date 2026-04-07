from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
import random

DEFAULT_DT = 0.01
DEFAULT_SOFTENING = 0.05


@dataclass(slots=True)
class Body:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    mass: float


def clone_bodies(bodies: list[Body]) -> list[Body]:
    return [
        Body(body.x, body.y, body.z, body.vx, body.vy, body.vz, body.mass)
        for body in bodies
    ]


def make_initial_state(
    n_bodies: int,
    seed: int = 42,
    position_scale: float = 1.0,
    velocity_scale: float = 0.15,
) -> list[Body]:
    rng = random.Random(seed)
    bodies: list[Body] = []
    total_mass = 0.0
    momentum_x = 0.0
    momentum_y = 0.0
    momentum_z = 0.0

    for _ in range(n_bodies):
        mass = rng.uniform(0.5, 2.0)
        body = Body(
            x=rng.uniform(-position_scale, position_scale),
            y=rng.uniform(-position_scale, position_scale),
            z=rng.uniform(-position_scale, position_scale),
            vx=rng.uniform(-velocity_scale, velocity_scale),
            vy=rng.uniform(-velocity_scale, velocity_scale),
            vz=rng.uniform(-velocity_scale, velocity_scale),
            mass=mass,
        )
        bodies.append(body)
        total_mass += mass
        momentum_x += body.vx * mass
        momentum_y += body.vy * mass
        momentum_z += body.vz * mass

    correction_x = momentum_x / total_mass
    correction_y = momentum_y / total_mass
    correction_z = momentum_z / total_mass
    for body in bodies:
        body.vx -= correction_x
        body.vy -= correction_y
        body.vz -= correction_z
    return bodies


def compute_accelerations(
    bodies: list[Body],
    softening: float = DEFAULT_SOFTENING,
) -> list[tuple[float, float, float]]:
    accelerations: list[tuple[float, float, float]] = []
    softening_sq = softening * softening

    for i, body_i in enumerate(bodies):
        ax = 0.0
        ay = 0.0
        az = 0.0
        for j, body_j in enumerate(bodies):
            if i == j:
                continue
            dx = body_j.x - body_i.x
            dy = body_j.y - body_i.y
            dz = body_j.z - body_i.z
            distance_sq = dx * dx + dy * dy + dz * dz + softening_sq
            inverse_distance = 1.0 / sqrt(distance_sq)
            inverse_distance_cubed = (
                inverse_distance * inverse_distance * inverse_distance
            )
            scale = body_j.mass * inverse_distance_cubed
            ax += dx * scale
            ay += dy * scale
            az += dz * scale
        accelerations.append((ax, ay, az))

    return accelerations


def step(
    bodies: list[Body],
    dt: float = DEFAULT_DT,
    softening: float = DEFAULT_SOFTENING,
) -> list[Body]:
    accelerations = compute_accelerations(bodies, softening=softening)
    next_bodies = clone_bodies(bodies)

    for body, (ax, ay, az) in zip(next_bodies, accelerations, strict=True):
        body.vx += ax * dt
        body.vy += ay * dt
        body.vz += az * dt
        body.x += body.vx * dt
        body.y += body.vy * dt
        body.z += body.vz * dt

    return next_bodies


def simulate(
    n_bodies: int,
    n_steps: int,
    dt: float = DEFAULT_DT,
    seed: int = 42,
    softening: float = DEFAULT_SOFTENING,
) -> list[Body]:
    bodies = make_initial_state(n_bodies=n_bodies, seed=seed)
    for _ in range(n_steps):
        bodies = step(bodies, dt=dt, softening=softening)
    return bodies


def total_momentum(bodies: list[Body]) -> tuple[float, float, float]:
    px = 0.0
    py = 0.0
    pz = 0.0
    for body in bodies:
        px += body.vx * body.mass
        py += body.vy * body.mass
        pz += body.vz * body.mass
    return px, py, pz


def body_state(body: Body) -> tuple[float, float, float, float, float, float, float]:
    return (body.x, body.y, body.z, body.vx, body.vy, body.vz, body.mass)


__all__ = [
    "DEFAULT_DT",
    "DEFAULT_SOFTENING",
    "Body",
    "body_state",
    "clone_bodies",
    "compute_accelerations",
    "make_initial_state",
    "simulate",
    "step",
    "total_momentum",
]
