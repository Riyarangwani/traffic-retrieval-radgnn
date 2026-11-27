"""Leakage-safe historical-state retrieval with FAISS or a NumPy fallback."""

from __future__ import annotations

import numpy as np
import torch

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover - depends on installation
    faiss = None


class FaissHistoricalRetriever:
    """Retrieves future trajectories following similar *training* histories.

    The index is fitted only on train windows. This is crucial: adding validation or
    test windows would leak future traffic states into evaluation.
    """

    def __init__(self, k: int = 8) -> None:
        self.k = k
        self.index: object | None = None
        self.keys: np.ndarray | None = None
        self.targets: np.ndarray | None = None
        self.times: np.ndarray | None = None
        self.horizon: int | None = None
        self.key_mean: np.ndarray | None = None
        self.key_std: np.ndarray | None = None

    @staticmethod
    def _embed(histories: np.ndarray) -> np.ndarray:
        """Compact state embedding: last observation plus recent temporal change."""
        last = histories[:, -1]
        delta = histories[:, -1] - histories[:, 0]
        return np.concatenate([last.reshape(len(histories), -1), delta.reshape(len(histories), -1)], axis=1)

    def fit(self, histories: np.ndarray, targets: np.ndarray, times: np.ndarray) -> "FaissHistoricalRetriever":
        keys = self._embed(histories).astype(np.float32)
        self.key_mean = keys.mean(axis=0, keepdims=True)
        self.key_std = np.maximum(keys.std(axis=0, keepdims=True), 1e-6)
        keys = (keys - self.key_mean) / self.key_std
        keys /= np.maximum(np.linalg.norm(keys, axis=1, keepdims=True), 1e-6)
        self.keys = keys.astype(np.float32)
        self.targets = targets.astype(np.float32)
        self.times = times.astype(np.int64)
        self.horizon = int(targets.shape[1])
        if faiss is not None:
            # HNSW performs approximate nearest-neighbour search for scalable use.
            index = faiss.IndexHNSWFlat(self.keys.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efSearch = 64
            index.add(self.keys)
            self.index = index
        return self

    def query(
        self, histories: torch.Tensor, query_times: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.keys is None or self.targets is None or self.times is None or self.horizon is None or self.key_mean is None or self.key_std is None:
            raise RuntimeError("fit retriever before querying")
        query = self._embed(histories.detach().cpu().numpy()).astype(np.float32)
        query = (query - self.key_mean) / self.key_std
        query /= np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-6)
        k = min(self.k, len(self.keys))
        if k < 1:
            raise ValueError("retrieval index needs at least one train window")
        # Training queries may only retrieve windows whose target horizon had already
        # completed at the query time. Evaluation queries retrieve train-period data.
        candidate_count = len(self.keys) if query_times is not None else k
        if self.index is not None:
            scores, indices = self.index.search(query.astype(np.float32), candidate_count)  # type: ignore[union-attr]
        else:
            similarities = query @ self.keys.T
            indices = np.argpartition(-similarities, kth=candidate_count - 1, axis=1)[:, :candidate_count]
            scores = np.take_along_axis(similarities, indices, axis=1)
            order = np.argsort(-scores, axis=1)
            indices = np.take_along_axis(indices, order, axis=1)
            scores = np.take_along_axis(scores, order, axis=1)
        if query_times is not None:
            requested_times = query_times.detach().cpu().numpy()
            retrieved_rows, score_rows = [], []
            for row_indices, row_scores, time in zip(indices, scores, requested_times):
                # The future target from a matched window must be observable before
                # this query. This prevents training-time future leakage.
                mask = self.times[row_indices] + self.horizon <= time
                valid_indices = row_indices[mask][:k]
                valid_scores = row_scores[mask][:k]
                row_targets = self.targets[valid_indices]
                if len(valid_indices) < k:
                    missing = k - len(valid_indices)
                    row_targets = np.concatenate(
                        [row_targets, np.zeros((missing, *self.targets.shape[1:]), dtype=np.float32)], axis=0
                    )
                    valid_scores = np.concatenate([valid_scores, np.full(missing, -1e9, dtype=np.float32)])
                retrieved_rows.append(row_targets)
                score_rows.append(valid_scores)
            retrieved = np.stack(retrieved_rows)
            scores = np.stack(score_rows)
        else:
            retrieved = self.targets[indices]  # [batch, k, horizon, nodes]
        return torch.from_numpy(retrieved), torch.from_numpy(scores.astype(np.float32))
