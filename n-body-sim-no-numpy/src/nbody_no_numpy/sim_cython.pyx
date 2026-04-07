# cython: language_level=3

from __future__ import annotations

cimport cython
from libc.math cimport sqrt
import random

DEFAULT_DT = 0.01
DEFAULT_SOFTENING = 0.05


cdef class Body:
    cdef public double x
    cdef public double y
    cdef public double z
    cdef public double vx
    cdef public double vy
    cdef public double vz
    cdef public double mass

    def __init__(self, double x, double y, double z, double vx, double vy, double vz, double mass):
        self.x = x
        self.y = y
        self.z = z
        self.vx = vx
        self.vy = vy
        self.vz = vz
        self.mass = mass


def clone_bodies(list bodies):
    cdef list clones = []
    cdef Body body
    for body in bodies:
        clones.append(Body(body.x, body.y, body.z, body.vx, body.vy, body.vz, body.mass))
    return clones


def make_initial_state(int n_bodies, int seed=42, double position_scale=1.0, double velocity_scale=0.15):
    cdef object rng = random.Random(seed)
    cdef list bodies = []
    cdef int index
    cdef double total_mass = 0.0
    cdef double momentum_x = 0.0
    cdef double momentum_y = 0.0
    cdef double momentum_z = 0.0
    cdef double mass
    cdef Body body
    cdef double correction_x
    cdef double correction_y
    cdef double correction_z

    for index in range(n_bodies):
        mass = rng.uniform(0.5, 2.0)
        body = Body(
            rng.uniform(-position_scale, position_scale),
            rng.uniform(-position_scale, position_scale),
            rng.uniform(-position_scale, position_scale),
            rng.uniform(-velocity_scale, velocity_scale),
            rng.uniform(-velocity_scale, velocity_scale),
            rng.uniform(-velocity_scale, velocity_scale),
            mass,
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


@cython.boundscheck(False)
@cython.wraparound(False)
def compute_accelerations(list bodies, double softening=DEFAULT_SOFTENING):
    cdef list accelerations = []
    cdef Py_ssize_t i, j, n_bodies = len(bodies)
    cdef Body body_i
    cdef Body body_j
    cdef double ax, ay, az
    cdef double dx, dy, dz, distance_sq, inverse_distance, inverse_distance_cubed, scale
    cdef double softening_sq = softening * softening

    for i in range(n_bodies):
        body_i = <Body>bodies[i]
        ax = 0.0
        ay = 0.0
        az = 0.0
        for j in range(n_bodies):
            if i == j:
                continue
            body_j = <Body>bodies[j]
            dx = body_j.x - body_i.x
            dy = body_j.y - body_i.y
            dz = body_j.z - body_i.z
            distance_sq = dx * dx + dy * dy + dz * dz + softening_sq
            inverse_distance = 1.0 / sqrt(distance_sq)
            inverse_distance_cubed = inverse_distance * inverse_distance * inverse_distance
            scale = body_j.mass * inverse_distance_cubed
            ax += dx * scale
            ay += dy * scale
            az += dz * scale
        accelerations.append((ax, ay, az))
    return accelerations


@cython.boundscheck(False)
@cython.wraparound(False)
def step(list bodies, double dt=DEFAULT_DT, double softening=DEFAULT_SOFTENING):
    cdef list next_bodies = clone_bodies(bodies)
    cdef list accelerations = compute_accelerations(next_bodies, softening=softening)
    cdef Py_ssize_t i, n_bodies = len(next_bodies)
    cdef Body body
    cdef tuple accel
    cdef double ax, ay, az

    for i in range(n_bodies):
        body = <Body>next_bodies[i]
        accel = accelerations[i]
        ax = accel[0]
        ay = accel[1]
        az = accel[2]
        body.vx += ax * dt
        body.vy += ay * dt
        body.vz += az * dt
        body.x += body.vx * dt
        body.y += body.vy * dt
        body.z += body.vz * dt
    return next_bodies


def simulate(int n_bodies, int n_steps, double dt=DEFAULT_DT, int seed=42, double softening=DEFAULT_SOFTENING):
    cdef list bodies = make_initial_state(n_bodies=n_bodies, seed=seed)
    cdef int step_index
    for step_index in range(n_steps):
        bodies = step(bodies, dt=dt, softening=softening)
    return bodies


def total_momentum(list bodies):
    cdef double px = 0.0
    cdef double py = 0.0
    cdef double pz = 0.0
    cdef Body body
    for body in bodies:
        px += body.vx * body.mass
        py += body.vy * body.mass
        pz += body.vz * body.mass
    return px, py, pz


def body_state(body):
    cdef Body typed_body = <Body>body
    return (
        typed_body.x,
        typed_body.y,
        typed_body.z,
        typed_body.vx,
        typed_body.vy,
        typed_body.vz,
        typed_body.mass,
    )
