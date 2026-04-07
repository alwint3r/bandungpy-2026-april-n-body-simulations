# cython: language_level=3

from __future__ import annotations

import numpy as np
cimport cython
cimport numpy as cnp
from libc.math cimport sqrt

from nbody.sim_pure import make_initial_state as _make_initial_state

cnp.import_array()

ctypedef cnp.float64_t float64_t

DEFAULT_G = 1.0
DEFAULT_SOFTENING = 0.05


def make_initial_state(
    int n_particles,
    int seed=42,
    double position_scale=1.0,
    double velocity_scale=0.15,
):
    return _make_initial_state(
        n_particles=n_particles,
        seed=seed,
        position_scale=position_scale,
        velocity_scale=velocity_scale,
    )


@cython.boundscheck(False)
@cython.wraparound(False)
def compute_forces(object positions, object masses, double G=DEFAULT_G, double softening=DEFAULT_SOFTENING):
    cdef cnp.ndarray[float64_t, ndim=2] pos_arr = np.ascontiguousarray(positions, dtype=np.float64)
    cdef cnp.ndarray[float64_t, ndim=1] mass_arr = np.ascontiguousarray(masses, dtype=np.float64)
    cdef Py_ssize_t n_particles = pos_arr.shape[0]
    cdef cnp.ndarray[float64_t, ndim=2] force_arr
    cdef double[:, :] pos_view
    cdef double[:] mass_view
    cdef double[:, :] force_view
    cdef Py_ssize_t i, j
    cdef double dx, dy, dz, distance_sq, inverse_distance, inverse_distance_cubed, scale

    if pos_arr.shape[1] != 3:
        raise ValueError("positions must have shape (n_particles, 3)")
    if mass_arr.shape[0] != n_particles:
        raise ValueError("masses must have shape (n_particles,)")

    force_arr = np.zeros((n_particles, 3), dtype=np.float64)
    pos_view = pos_arr
    mass_view = mass_arr
    force_view = force_arr

    with nogil:
        for i in range(n_particles):
            for j in range(n_particles):
                if i == j:
                    continue
                dx = pos_view[j, 0] - pos_view[i, 0]
                dy = pos_view[j, 1] - pos_view[i, 1]
                dz = pos_view[j, 2] - pos_view[i, 2]
                distance_sq = dx * dx + dy * dy + dz * dz + softening * softening
                inverse_distance = 1.0 / sqrt(distance_sq)
                inverse_distance_cubed = inverse_distance * inverse_distance * inverse_distance
                scale = G * mass_view[i] * mass_view[j] * inverse_distance_cubed
                force_view[i, 0] += dx * scale
                force_view[i, 1] += dy * scale
                force_view[i, 2] += dz * scale

    return force_arr


@cython.boundscheck(False)
@cython.wraparound(False)
def step(
    object positions,
    object velocities,
    object masses,
    double dt,
    double G=DEFAULT_G,
    double softening=DEFAULT_SOFTENING,
):
    cdef cnp.ndarray[float64_t, ndim=2] pos_arr = np.ascontiguousarray(positions, dtype=np.float64)
    cdef cnp.ndarray[float64_t, ndim=2] vel_arr = np.ascontiguousarray(velocities, dtype=np.float64)
    cdef cnp.ndarray[float64_t, ndim=1] mass_arr = np.ascontiguousarray(masses, dtype=np.float64)
    cdef Py_ssize_t n_particles = pos_arr.shape[0]
    cdef cnp.ndarray[float64_t, ndim=2] force_arr
    cdef cnp.ndarray[float64_t, ndim=2] new_pos_arr
    cdef cnp.ndarray[float64_t, ndim=2] new_force_arr
    cdef cnp.ndarray[float64_t, ndim=2] new_vel_arr
    cdef double[:, :] pos_view
    cdef double[:, :] vel_view
    cdef double[:] mass_view
    cdef double[:, :] force_view
    cdef double[:, :] new_pos_view
    cdef double[:, :] new_force_view
    cdef double[:, :] new_vel_view
    cdef Py_ssize_t i, axis
    cdef double inv_mass, old_acceleration, new_acceleration, dt_sq

    if pos_arr.shape[1] != 3:
        raise ValueError("positions must have shape (n_particles, 3)")
    if vel_arr.shape[0] != n_particles or vel_arr.shape[1] != 3:
        raise ValueError("velocities must have shape (n_particles, 3)")
    if mass_arr.shape[0] != n_particles:
        raise ValueError("masses must have shape (n_particles,)")

    force_arr = compute_forces(pos_arr, mass_arr, G=G, softening=softening)
    new_pos_arr = np.empty_like(pos_arr)

    pos_view = pos_arr
    vel_view = vel_arr
    mass_view = mass_arr
    force_view = force_arr
    new_pos_view = new_pos_arr
    dt_sq = dt * dt

    with nogil:
        for i in range(n_particles):
            inv_mass = 1.0 / mass_view[i]
            for axis in range(3):
                new_pos_view[i, axis] = (
                    pos_view[i, axis]
                    + vel_view[i, axis] * dt
                    + 0.5 * force_view[i, axis] * inv_mass * dt_sq
                )

    new_force_arr = compute_forces(new_pos_arr, mass_arr, G=G, softening=softening)
    new_vel_arr = np.empty_like(vel_arr)
    new_force_view = new_force_arr
    new_vel_view = new_vel_arr

    with nogil:
        for i in range(n_particles):
            inv_mass = 1.0 / mass_view[i]
            for axis in range(3):
                old_acceleration = force_view[i, axis] * inv_mass
                new_acceleration = new_force_view[i, axis] * inv_mass
                new_vel_view[i, axis] = vel_view[i, axis] + 0.5 * (old_acceleration + new_acceleration) * dt

    return new_pos_arr, new_vel_arr


def simulate(
    int n_particles,
    int n_steps,
    double dt,
    double G=DEFAULT_G,
    int seed=42,
    double softening=DEFAULT_SOFTENING,
):
    cdef object positions
    cdef object velocities
    cdef object masses
    cdef int step_index

    positions, velocities, masses = _make_initial_state(n_particles=n_particles, seed=seed)
    for step_index in range(n_steps):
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
    int n_particles,
    int n_steps,
    double dt,
    double G=DEFAULT_G,
    int seed=42,
    double softening=DEFAULT_SOFTENING,
):
    cdef object positions
    cdef object velocities
    cdef object masses
    cdef cnp.ndarray[float64_t, ndim=3] history = np.empty((n_steps + 1, n_particles, 3), dtype=np.float64)
    cdef int step_index

    positions, velocities, masses = _make_initial_state(n_particles=n_particles, seed=seed)
    history[0] = positions
    for step_index in range(1, n_steps + 1):
        positions, velocities = step(
            positions,
            velocities,
            masses,
            dt=dt,
            G=G,
            softening=softening,
        )
        history[step_index] = positions
    return history, velocities, masses
