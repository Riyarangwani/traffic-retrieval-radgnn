"""Data loading, normalization, and chronological window construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class StandardScaler:
    """Feature-wise scaler fitted only on the training period."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "StandardScaler":
        mean = values.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        std = values.std(axis=(0, 1), keepdims=True).astype(np.float32)
        return cls(mean=mean, std=np.maximum(std, 1e-6))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.std).astype(np.float32)

    def inverse_target(self, values: np.ndarray) -> np.ndarray:
        """Inverse-transform target tensors shaped [..., nodes]."""
        return values * float(self.std[0, 0, 0]) + float(self.mean[0, 0, 0])


def load_traffic_data(data_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load `data.npz` and `adj.npz` from a dataset directory.

    `data.npz` must contain a `data` array with shape [time, nodes, features].
    `adj.npz` must contain an `adj` array with shape [nodes, nodes].
    """
    data_dir = Path(data_dir)
    with np.load(data_dir / "data.npz") as source:
        data = source["data"].astype(np.float32)
    with np.load(data_dir / "adj.npz") as source:
        adj = source["adj"].astype(np.float32)
    if data.ndim != 3:
        raise ValueError("data must have shape [time, nodes, features]")
    if adj.shape != (data.shape[1], data.shape[1]):
        raise ValueError("adjacency shape must be [nodes, nodes]")
    return data, adj


def normalized_adjacency(adj: np.ndarray) -> np.ndarray:
    """Return symmetric normalized adjacency with self loops."""
    adj = np.maximum(adj, 0).astype(np.float32)
    adj = adj + np.eye(adj.shape[0], dtype=np.float32)
    degree = adj.sum(axis=1)
    inv_sqrt = np.power(np.maximum(degree, 1e-6), -0.5)
    return (inv_sqrt[:, None] * adj * inv_sqrt[None, :]).astype(np.float32)


class TrafficWindowDataset(Dataset):
    """Chronological history/target windows, indexed by prediction start time."""

    def __init__(
        self,
        data: np.ndarray,
        indices: np.ndarray,
        history: int,
        horizon: int,
    ) -> None:
        self.data = data
        self.indices = indices
        self.history = history
        self.horizon = horizon

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        t = int(self.indices[item])
        history = self.data[t - self.history : t]
        target = self.data[t : t + self.horizon, :, 0]
        return {
            "x": torch.from_numpy(history),
            "y": torch.from_numpy(target),
            "time": torch.tensor(t, dtype=torch.long),
        }


def make_splits(
    data: np.ndarray,
    history: int,
    horizon: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
) -> tuple[TrafficWindowDataset, TrafficWindowDataset, TrafficWindowDataset, StandardScaler]:
    """Create non-overlapping chronological splits and fit scaler on train data only."""
    total_time = data.shape[0]
    train_end = int(total_time * train_ratio)
    val_end = int(total_time * (train_ratio + val_ratio))
    if train_end <= history + horizon or val_end <= train_end + horizon:
        raise ValueError("dataset is too short for selected history/horizon and splits")

    scaler = StandardScaler.fit(data[:train_end])
    scaled = scaler.transform(data)
    valid_starts = np.arange(history, total_time - horizon + 1)
    train_idx = valid_starts[valid_starts < train_end - horizon + 1]
    val_idx = valid_starts[(valid_starts >= train_end) & (valid_starts < val_end - horizon + 1)]
    test_idx = valid_starts[valid_starts >= val_end]
    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise ValueError("one split is empty; use more data or shorter windows")
    return (
        TrafficWindowDataset(scaled, train_idx, history, horizon),
        TrafficWindowDataset(scaled, val_idx, history, horizon),
        TrafficWindowDataset(scaled, test_idx, history, horizon),
        scaler,
    )
