from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import faiss
import torch
from ts.torch_handler.base_handler import BaseHandler

LOGGER = logging.getLogger(__name__)


class MLP(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float):
        super().__init__()
        layers: List[torch.nn.Module] = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.append(torch.nn.Linear(prev, hidden))
            layers.append(torch.nn.ReLU())
            layers.append(torch.nn.Dropout(dropout))
            prev = hidden
        self.net = torch.nn.Sequential(*layers) if layers else torch.nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TwoTowerModel(torch.nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int,
        hidden_dims: List[int],
        dropout: float,
    ) -> None:
        super().__init__()
        self.user_embedding = torch.nn.Embedding(num_users, embedding_dim)
        self.item_embedding = torch.nn.Embedding(num_items, embedding_dim)
        self.user_mlp = MLP(embedding_dim, hidden_dims, dropout)
        self.item_mlp = MLP(embedding_dim, hidden_dims, dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        torch.nn.init.xavier_uniform_(self.user_embedding.weight)
        torch.nn.init.xavier_uniform_(self.item_embedding.weight)

    def encode_users(self, user_indices: torch.Tensor) -> torch.Tensor:
        emb = self.user_embedding(user_indices)
        return torch.nn.functional.normalize(self.user_mlp(emb), dim=-1)

    def encode_items(self, item_indices: torch.Tensor) -> torch.Tensor:
        emb = self.item_embedding(item_indices)
        return torch.nn.functional.normalize(self.item_mlp(emb), dim=-1)


class RecallHandler(BaseHandler):
    def __init__(self) -> None:
        super().__init__()
        self.initialized = False
        self.model: TwoTowerModel | None = None
        self.index: faiss.Index | None = None
        self.user_index: Dict[str, int] = {}
        self.user_ids: List[str] = []
        self.item_ids: List[str] = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def initialize(self, ctx):
        properties = ctx.system_properties
        model_dir = Path(properties.get("model_dir", "."))

        metadata_path = Path(
            os.getenv("TWO_TOWER_METADATA", model_dir / "metadata.json")
        )
        index_path = Path(os.getenv("FAISS_INDEX_PATH", model_dir / "items.index"))
        state_dict_path = Path(
            os.getenv("TWO_TOWER_STATE_DICT", model_dir / "two_tower.pt")
        )

        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)

        embedding_dim = metadata.get("embedding_dim", 128)
        hidden_dims = metadata.get("hidden_dims", [256, 128])
        dropout = float(metadata.get("dropout", 0.1))
        self.user_ids = metadata["user_ids"]
        self.item_ids = metadata["item_ids"]
        self.user_index = {user_id: idx for idx, user_id in enumerate(self.user_ids)}

        self.model = TwoTowerModel(
            num_users=len(self.user_ids),
            num_items=len(self.item_ids),
            embedding_dim=embedding_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        ).to(self.device)
        state_dict = torch.load(state_dict_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.index = faiss.read_index(str(index_path))

        self.initialized = True
        LOGGER.info("Recall handler initialized with %d users, %d items", len(self.user_ids), len(self.item_ids))

    def preprocess(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        requests: List[Dict[str, Any]] = []
        for row in data:
            body = row.get("body")
            if body is None:
                continue
            if isinstance(body, (bytes, bytearray)):
                body = body.decode("utf-8")
            if isinstance(body, str):
                body = json.loads(body)
            requests.append(body)
        return requests

    def inference(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if self.model is None or self.index is None:
            raise RuntimeError("Handler not initialized")

        responses: List[Dict[str, Any]] = []
        for payload in data:
            user_id = payload.get("user_id")
            top_k = int(payload.get("top_k", 50))
            if user_id not in self.user_index:
                responses.append({"user_id": user_id, "candidates": []})
                continue

            user_idx = torch.tensor([self.user_index[user_id]], device=self.device)
            with torch.no_grad():
                user_vec = self.model.encode_users(user_idx).cpu().numpy()
            scores, indices = self.index.search(user_vec, top_k)
            candidates = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.item_ids):
                    continue
                candidates.append(
                    {"item_id": self.item_ids[int(idx)], "score": float(score)}
                )
            responses.append({"user_id": user_id, "candidates": candidates})
        return responses

    def postprocess(self, data: List[Dict[str, Any]]) -> List[str]:
        return [json.dumps(record) for record in data]


_service = RecallHandler()

