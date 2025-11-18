from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Sequence[int], dropout: float):
        super().__init__()
        layers = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev, hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = hidden
        self.net = nn.Sequential(*layers) if layers else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.net(x)


class TwoTowerModel(nn.Module):
    """
    Minimal Two-Tower DNN with embedding lookups for user and item IDs.
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int,
        hidden_dims: Sequence[int],
        dropout: float,
    ) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.user_mlp = MLP(embedding_dim, hidden_dims, dropout)
        self.item_mlp = MLP(embedding_dim, hidden_dims, dropout)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

    def encode_users(self, user_indices: torch.Tensor) -> torch.Tensor:
        emb = self.user_embedding(user_indices)
        return F.normalize(self.user_mlp(emb), dim=-1)

    def encode_items(self, item_indices: torch.Tensor) -> torch.Tensor:
        emb = self.item_embedding(item_indices)
        return F.normalize(self.item_mlp(emb), dim=-1)

    def forward(  # type: ignore[override]
        self, user_indices: torch.Tensor, item_indices: torch.Tensor
    ) -> torch.Tensor:
        user_vecs = self.encode_users(user_indices)
        item_vecs = self.encode_items(item_indices)
        return (user_vecs * item_vecs).sum(dim=-1)

