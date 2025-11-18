from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml


@dataclass(frozen=True)
class GuardrailConfig:
    ctr_delta_min: float
    conv_delta_min: float
    add_to_cart_delta_min: float
    latency_p95_max_ms: float
    error_rate_max: float


@dataclass(frozen=True)
class MonitoringConfig:
    metrics_topic: str
    checkpoint_dir: Path
    ingestion_lag_sla_seconds: int


@dataclass(frozen=True)
class ExperimentMetadata:
    name: str
    description: str
    bucket_seed: int
    treatment_ratio: float
    min_sample_size: int


@dataclass(frozen=True)
class ExperimentConfig:
    experiment: ExperimentMetadata
    guardrails: GuardrailConfig
    monitoring: MonitoringConfig


def _expand(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = _expand(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    experiment = ExperimentMetadata(
        name=raw["experiment"]["name"],
        description=raw["experiment"]["description"],
        bucket_seed=int(raw["experiment"]["bucket_seed"]),
        treatment_ratio=float(raw["experiment"]["treatment_ratio"]),
        min_sample_size=int(raw["experiment"]["min_sample_size"]),
    )
    guardrails = GuardrailConfig(
        ctr_delta_min=float(raw["guardrails"]["ctr_delta_min"]),
        conv_delta_min=float(raw["guardrails"]["conv_delta_min"]),
        add_to_cart_delta_min=float(raw["guardrails"]["add_to_cart_delta_min"]),
        latency_p95_max_ms=float(raw["guardrails"]["latency_p95_max_ms"]),
        error_rate_max=float(raw["guardrails"]["error_rate_max"]),
    )
    monitoring = MonitoringConfig(
        metrics_topic=raw["monitoring"]["metrics_topic"],
        checkpoint_dir=_expand(raw["monitoring"]["checkpoint_dir"]),
        ingestion_lag_sla_seconds=int(
            raw["monitoring"]["ingestion_lag_sla_seconds"]
        ),
    )

    return ExperimentConfig(
        experiment=experiment, guardrails=guardrails, monitoring=monitoring
    )

