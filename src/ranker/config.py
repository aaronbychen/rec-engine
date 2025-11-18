from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RankerDataConfig:
    clickstream_delta: Path
    session_features_delta: Path
    user_profile_delta: Path
    catalog_delta: Path
    negative_ratio: int


@dataclass(frozen=True)
class RankerModelConfig:
    max_depth: int
    learning_rate: float
    n_estimators: int
    subsample: float
    colsample_bytree: float
    reg_lambda: float
    reg_alpha: float
    tree_method: str
    seed: int


@dataclass(frozen=True)
class RankerOutputConfig:
    model_path: Path
    feature_metadata: Path


@dataclass(frozen=True)
class RankerConfig:
    data: RankerDataConfig
    model: RankerModelConfig
    output: RankerOutputConfig


def _expand(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def load_ranker_config(path: str | Path) -> RankerConfig:
    config_path = _expand(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    data = RankerDataConfig(
        clickstream_delta=_expand(raw["data"]["clickstream_delta"]),
        session_features_delta=_expand(raw["data"]["session_features_delta"]),
        user_profile_delta=_expand(raw["data"]["user_profile_delta"]),
        catalog_delta=_expand(raw["data"]["catalog_delta"]),
        negative_ratio=int(raw["data"]["negative_ratio"]),
    )
    model = RankerModelConfig(
        max_depth=int(raw["model"]["max_depth"]),
        learning_rate=float(raw["model"]["learning_rate"]),
        n_estimators=int(raw["model"]["n_estimators"]),
        subsample=float(raw["model"]["subsample"]),
        colsample_bytree=float(raw["model"]["colsample_bytree"]),
        reg_lambda=float(raw["model"]["reg_lambda"]),
        reg_alpha=float(raw["model"]["reg_alpha"]),
        tree_method=str(raw["model"]["tree_method"]),
        seed=int(raw["model"]["seed"]),
    )
    output = RankerOutputConfig(
        model_path=_expand(raw["output"]["model_path"]),
        feature_metadata=_expand(raw["output"]["feature_metadata"]),
    )
    return RankerConfig(data=data, model=model, output=output)

