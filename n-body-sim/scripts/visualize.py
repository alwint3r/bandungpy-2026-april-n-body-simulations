from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nbody import sim_pure


def load_module(name: str) -> ModuleType:
    return importlib.import_module(f"nbody.{name}")


def generate_history(
    module: ModuleType, n_particles: int, n_steps: int, dt: float, seed: int
) -> np.ndarray:
    positions, velocities, masses = sim_pure.make_initial_state(
        n_particles=n_particles, seed=seed
    )
    history = np.empty((n_steps + 1, n_particles, 3), dtype=np.float64)
    history[0] = positions
    for index in range(1, n_steps + 1):
        positions, velocities = module.step(positions, velocities, masses, dt=dt)
        history[index] = positions
    return history


def save_snapshot(history: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].scatter(history[0, :, 0], history[0, :, 1], s=10, alpha=0.8)
    axes[0].set_title("Initial state")
    axes[1].scatter(history[-1, :, 0], history[-1, :, 1], s=10, alpha=0.8)
    axes[1].set_title("Final state")
    for axis in axes:
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_aspect("equal")
        axis.grid(alpha=0.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_animation(history: np.ndarray, path: Path) -> bool:
    fig, ax = plt.subplots(figsize=(6, 6))
    scatter = ax.scatter(history[0, :, 0], history[0, :, 1], s=12, alpha=0.8)
    limit = float(np.abs(history[:, :, :2]).max()) * 1.1
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("N-body trajectories")
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

    def update(frame: int):
        scatter.set_offsets(history[frame, :, :2])
        ax.set_title(f"N-body trajectories (step {frame})")
        return (scatter,)

    animation = FuncAnimation(
        fig, update, frames=history.shape[0], interval=40, blit=True
    )

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        animation.save(path, writer=PillowWriter(fps=20))
        saved = True
    except Exception:
        saved = False
    finally:
        plt.close(fig)
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create static and animated N-body visualizations."
    )
    parser.add_argument(
        "--impl",
        default="sim_pure",
        choices=["sim_pure", "sim_nuitka", "sim_cython"],
        help="Implementation to visualize.",
    )
    parser.add_argument(
        "--particles", type=int, default=180, help="Number of particles."
    )
    parser.add_argument(
        "--steps", type=int, default=120, help="Number of integration steps."
    )
    parser.add_argument("--dt", type=float, default=0.01, help="Integration timestep.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    module = load_module(args.impl)
    history = generate_history(
        module,
        n_particles=args.particles,
        n_steps=args.steps,
        dt=args.dt,
        seed=args.seed,
    )

    snapshot_path = ROOT / "output" / "trajectory_snapshot.png"
    save_snapshot(history, snapshot_path)
    print(f"Snapshot saved to {snapshot_path}")

    animation_path = ROOT / "output" / "trajectory.gif"
    if save_animation(history, animation_path):
        print(f"Animation saved to {animation_path}")
    else:
        print("Animation export unavailable; snapshot still generated.")


if __name__ == "__main__":
    main()
