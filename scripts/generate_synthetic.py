"""Generate a small traffic-like dataset for pipeline smoke tests only.

This synthetic data must never be used to support claims in a research paper.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic")
    parser.add_argument("--time-steps", type=int, default=480)
    parser.add_argument("--nodes", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    positions = rng.uniform(0, 1, (args.nodes, 2))
    distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
    adjacency = (distances < 0.28).astype(np.float32)
    np.fill_diagonal(adjacency, 0)
    adjacency = np.maximum(adjacency, adjacency.T)

    values = np.empty((args.time_steps, args.nodes), dtype=np.float32)
    values[0] = 45 + rng.normal(0, 2, args.nodes)
    degree = np.maximum(adjacency.sum(axis=1, keepdims=True), 1)
    neighbor_matrix = adjacency / degree
    for t in range(1, args.time_steps):
        periodic = 7 * np.sin(2 * np.pi * t / 48) + 3 * np.sin(2 * np.pi * t / 144)
        neighbor_effect = neighbor_matrix @ values[t - 1]
        values[t] = 0.65 * values[t - 1] + 0.25 * neighbor_effect + periodic + rng.normal(0, 1.5, args.nodes)
    time_feature = np.tile(np.arange(args.time_steps, dtype=np.float32)[:, None] % 48 / 48, (1, args.nodes))
    data = np.stack([values, time_feature], axis=-1)
    np.savez_compressed(output / "data.npz", data=data)
    np.savez_compressed(output / "adj.npz", adj=adjacency)
    print(f"Created synthetic dataset in {output.resolve()}")


if __name__ == "__main__":
    main()
