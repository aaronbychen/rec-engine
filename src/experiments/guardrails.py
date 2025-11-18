from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .config import ExperimentConfig


@dataclass(frozen=True)
class ExperimentMetrics:
    ctr: float
    conversion_rate: float
    add_to_cart_rate: float
    latency_p95_ms: float
    error_rate: float

    @classmethod
    def from_counts(
        cls,
        *,
        impressions: int,
        clicks: int,
        orders: int,
        add_to_carts: int,
        latency_samples_ms: np.ndarray,
        errors: int,
    ) -> "ExperimentMetrics":
        ctr = clicks / impressions if impressions else 0.0
        conversion = orders / impressions if impressions else 0.0
        atc = add_to_carts / impressions if impressions else 0.0
        latency_p95 = float(np.percentile(latency_samples_ms, 95)) if len(latency_samples_ms) else 0.0
        err_rate = errors / impressions if impressions else 0.0
        return cls(
            ctr=ctr,
            conversion_rate=conversion,
            add_to_cart_rate=atc,
            latency_p95_ms=latency_p95,
            error_rate=err_rate,
        )


def evaluate_guardrails(
    config: ExperimentConfig,
    *,
    treatment: ExperimentMetrics,
    control: ExperimentMetrics,
) -> Dict[str, bool]:
    deltas = {
        "ctr_delta": treatment.ctr - control.ctr,
        "conversion_delta": treatment.conversion_rate - control.conversion_rate,
        "add_to_cart_delta": treatment.add_to_cart_rate - control.add_to_cart_rate,
    }

    checks = {
        "ctr_delta": deltas["ctr_delta"] >= config.guardrails.ctr_delta_min,
        "conversion_delta": deltas["conversion_delta"]
        >= config.guardrails.conv_delta_min,
        "add_to_cart_delta": deltas["add_to_cart_delta"]
        >= config.guardrails.add_to_cart_delta_min,
        "latency_p95": treatment.latency_p95_ms <= config.guardrails.latency_p95_max_ms,
        "error_rate": treatment.error_rate <= config.guardrails.error_rate_max,
    }
    return checks

