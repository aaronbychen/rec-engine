from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import torch

from ..models.two_tower.model import TwoTowerModel


def _load_metadata(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_model(state_dict_path: Path, metadata: Dict[str, object]) -> TwoTowerModel:
    embedding_dim = int(metadata["embedding_dim"])
    hidden_dims = metadata.get("hidden_dims", [256, 128])
    dropout = float(metadata.get("dropout", 0.1))
    model = TwoTowerModel(
        num_users=len(metadata["user_ids"]),
        num_items=len(metadata["item_ids"]),
        embedding_dim=embedding_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
    )
    state_dict = torch.load(state_dict_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _quantize_embeddings(embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    min_vals = embeddings.min(axis=0)
    max_vals = embeddings.max(axis=0)
    denom = np.where((max_vals - min_vals) == 0, 1.0, (max_vals - min_vals))
    scaled = (embeddings - min_vals) / denom
    quantized = np.clip(np.round(scaled * 255), 0, 255).astype(np.uint8)
    return quantized, min_vals, denom


def _build_neighbors(
    index_path: Path, embeddings: np.ndarray, item_ids: List[str], top_k: int
) -> Dict[str, List[str]]:
    index = faiss.read_index(str(index_path))
    _, neighbors = index.search(embeddings.astype("float32"), top_k + 1)
    out: Dict[str, List[str]] = {}
    for item_idx, row in enumerate(neighbors):
        item_id = item_ids[item_idx]
        neigh_ids = [
            item_ids[idx]
            for idx in row
            if idx >= 0 and idx < len(item_ids) and idx != item_idx
        ]
        out[item_id] = neigh_ids[:top_k]
    return out


def build_mobile_cache(
    *,
    metadata_path: Path,
    state_dict_path: Path,
    index_path: Path,
    output_path: Path,
    top_items: int,
    neighbors: int,
) -> None:
    metadata = _load_metadata(metadata_path)
    model = _load_model(state_dict_path, metadata)
    item_ids: List[str] = metadata["item_ids"]
    subset_item_ids = item_ids[:top_items]

    with torch.no_grad():
        item_indices = torch.arange(len(item_ids))
        embeddings = model.encode_items(item_indices).cpu().numpy()

    quantized, min_vals, denom = _quantize_embeddings(embeddings[:top_items])
    neighbor_map = _build_neighbors(index_path, embeddings, item_ids, neighbors)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "embedding_dim": int(metadata["embedding_dim"]),
        "quantization": {
            "min": min_vals.tolist(),
            "scale": denom.tolist(),
        },
        "items": [
            {
                "item_id": subset_item_ids[idx],
                "embedding_bytes": quantized[idx].tolist(),
                "neighbors": neighbor_map.get(subset_item_ids[idx], []),
            }
            for idx in range(len(subset_item_ids))
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build on-device cache payload")
    parser.add_argument(
        "--metadata",
        type=str,
        default="artifacts/two_tower/metadata.json",
        help="Two-Tower metadata JSON",
    )
    parser.add_argument(
        "--state-dict",
        type=str,
        default="artifacts/two_tower/two_tower.pt",
        help="Model state dict path",
    )
    parser.add_argument(
        "--faiss-index",
        type=str,
        default="artifacts/faiss/items.index",
        help="Faiss index file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/cache/mobile_cache.json",
        help="Output JSON for on-device cache",
    )
    parser.add_argument(
        "--top-items",
        type=int,
        default=1000,
        help="Number of items to include in the cache",
    )
    parser.add_argument(
        "--neighbors",
        type=int,
        default=10,
        help="Number of neighbor recommendations per item",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    build_mobile_cache(
        metadata_path=Path(args.metadata),
        state_dict_path=Path(args.state_dict),
        index_path=Path(args.faiss_index),
        output_path=Path(args.output),
        top_items=args.top_items,
        neighbors=args.neighbors,
    )


if __name__ == "__main__":
    main()

