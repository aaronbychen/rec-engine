from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Mapping, Sequence

import yaml


@dataclass(frozen=True)
class DataConfig:
    clickstream_delta: Path
    catalog_delta: Path


@dataclass(frozen=True)
class ModelHyperParams:
    embedding_dim: int
    hidden_dims: Sequence[int]
    dropout: float


@dataclass(frozen=True)
class TrainingHyperParams:
    batch_size: int
    num_epochs: int
    lr: float
    weight_decay: float
    negative_samples: int
    seed: int
    device: str


@dataclass(frozen=True)
class OutputConfig:
    model_dir: Path
    faiss_index: Path
    metadata_path: Path


@dataclass(frozen=True)
class TwoTowerTrainingConfig:
    data: DataConfig
    model: ModelHyperParams
    training: TrainingHyperParams
    output: OutputConfig


def _expand_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def load_training_config(path: str | Path) -> TwoTowerTrainingConfig:
    config_path = _expand_path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    data = DataConfig(
        clickstream_delta=_expand_path(raw["data"]["clickstream_delta"]),
        catalog_delta=_expand_path(raw["data"]["catalog_delta"]),
    )
    model = ModelHyperParams(
        embedding_dim=int(raw["model"]["embedding_dim"]),
        hidden_dims=tuple(raw["model"]["hidden_dims"]),
        dropout=float(raw["model"]["dropout"]),
    )
    training = TrainingHyperParams(
        batch_size=int(raw["training"]["batch_size"]),
        num_epochs=int(raw["training"]["num_epochs"]),
        lr=float(raw["training"]["lr"]),
        weight_decay=float(raw["training"]["weight_decay"]),
        negative_samples=int(raw["training"]["negative_samples"]),
        seed=int(raw["training"]["seed"]),
        device=str(raw["training"]["device"]),
    )
    output = OutputConfig(
        model_dir=_expand_path(raw["output"]["model_dir"]),
        faiss_index=_expand_path(raw["output"]["faiss_index"]),
        metadata_path=_expand_path(raw["output"]["metadata_path"]),
    )

    return TwoTowerTrainingConfig(
        data=data,
        model=model,
        training=training,
        output=output,
    )

