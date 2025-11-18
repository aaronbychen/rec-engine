from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class KafkaConfig:
    bootstrap_servers: str
    session_timeout_ms: int
    topics: Mapping[str, str]


@dataclass(frozen=True)
class SparkConfig:
    app_name: str
    shuffle_partitions: int
    checkpoint_root: Path
    trigger_seconds: int


@dataclass(frozen=True)
class DeltaConfig:
    base_path: Path


@dataclass(frozen=True)
class RedisConfig:
    host: str
    port: int
    db: int
    ttl_seconds: int


@dataclass(frozen=True)
class FeatureStoreConfig:
    redis_prefix: str
    write_mode: str


@dataclass(frozen=True)
class IngestionConfig:
    kafka: KafkaConfig
    spark: SparkConfig
    delta: DeltaConfig
    redis: RedisConfig
    feature_store: FeatureStoreConfig

    @property
    def checkpoint_root(self) -> Path:
        return self.spark.checkpoint_root

    @property
    def delta_base_path(self) -> Path:
        return self.delta.base_path


def _expand_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _load_yaml(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_config(path: str | Path) -> IngestionConfig:
    config_path = _expand_path(path)
    raw = _load_yaml(config_path)

    kafka = KafkaConfig(
        bootstrap_servers=raw["kafka"]["bootstrap_servers"],
        session_timeout_ms=int(raw["kafka"]["session_timeout_ms"]),
        topics=dict(raw["kafka"]["topics"]),
    )
    spark = SparkConfig(
        app_name=raw["spark"]["app_name"],
        shuffle_partitions=int(raw["spark"]["shuffle_partitions"]),
        checkpoint_root=_expand_path(raw["spark"]["checkpoint_root"]),
        trigger_seconds=int(raw["spark"]["trigger_seconds"]),
    )
    delta_conf = DeltaConfig(base_path=_expand_path(raw["delta"]["base_path"]))
    redis_conf = RedisConfig(
        host=raw["redis"]["host"],
        port=int(raw["redis"]["port"]),
        db=int(raw["redis"]["db"]),
        ttl_seconds=int(raw["redis"]["ttl_seconds"]),
    )
    feature_store_conf = FeatureStoreConfig(
        redis_prefix=raw["feature_store"]["redis_prefix"],
        write_mode=raw["feature_store"]["write_mode"],
    )

    return IngestionConfig(
        kafka=kafka,
        spark=spark,
        delta=delta_conf,
        redis=redis_conf,
        feature_store=feature_store_conf,
    )

