"""Retrieval-augmented dynamic graph neural-network models."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class DynamicGraphLayer(nn.Module):
    def __init__(self, hidden_dim: int, base_adjacency: torch.Tensor, use_dynamic_graph: bool = True) -> None:
        super().__init__()
        self.register_buffer("base_adjacency", base_adjacency)
        self.use_dynamic_graph = use_dynamic_graph
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.output = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        # states: [batch, nodes, hidden]
        base = self.base_adjacency.unsqueeze(0).expand(states.size(0), -1, -1)
        if self.use_dynamic_graph:
            scale = states.size(-1) ** -0.5
            scores = torch.matmul(self.query(states), self.key(states).transpose(-1, -2)) * scale
            adaptive = torch.softmax(scores, dim=-1)
            adjacency = 0.5 * base + 0.5 * adaptive
        else:
            adjacency = base
        return F.relu(self.output(torch.bmm(adjacency, states)))


class RetrievalAugmentedDynamicGNN(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        input_dim: int,
        horizon: int,
        base_adjacency: torch.Tensor,
        hidden_dim: int = 64,
        use_retrieval: bool = True,
        use_dynamic_graph: bool = True,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.num_nodes = num_nodes
        self.use_retrieval = use_retrieval
        self.temporal_encoder = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.graph_layer = DynamicGraphLayer(hidden_dim, base_adjacency, use_dynamic_graph)
        self.retrieval_gate = nn.Sequential(nn.Linear(hidden_dim + horizon, hidden_dim), nn.Sigmoid())
        self.retrieval_projection = nn.Linear(horizon, hidden_dim)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, horizon))

    def forward(
        self,
        x: torch.Tensor,
        retrieved: torch.Tensor | None = None,
        scores: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: [batch, history, nodes, features]
        batch, history, nodes, features = x.shape
        temporal_input = x.permute(0, 2, 1, 3).reshape(batch * nodes, history, features)
        encoded, _ = self.temporal_encoder(temporal_input)
        states = encoded[:, -1].reshape(batch, nodes, -1)
        states = self.graph_layer(states)

        if self.use_retrieval and retrieved is not None and scores is not None:
            # Weight retrieved future trajectories by normalized cosine similarity.
            weights = torch.softmax(scores, dim=1).unsqueeze(-1).unsqueeze(-1)
            prior = (retrieved * weights).sum(dim=1).permute(0, 2, 1)  # [batch, nodes, horizon]
            gate = self.retrieval_gate(torch.cat([states, prior], dim=-1))
            states = states + gate * self.retrieval_projection(prior)
        output = self.head(states).permute(0, 2, 1)
        return output


class GRUBaseline(nn.Module):
    def __init__(self, input_dim: int, horizon: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.temporal_encoder = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, horizon)

    def forward(self, x: torch.Tensor, retrieved: torch.Tensor | None = None, scores: torch.Tensor | None = None) -> torch.Tensor:
        batch, history, nodes, features = x.shape
        flattened = x.permute(0, 2, 1, 3).reshape(batch * nodes, history, features)
        encoded, _ = self.temporal_encoder(flattened)
        return self.head(encoded[:, -1]).reshape(batch, nodes, -1).permute(0, 2, 1)
