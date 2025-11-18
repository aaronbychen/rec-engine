from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession

from .config import ExperimentConfig, load_experiment_config
from .guardrails import ExperimentMetrics, evaluate_guardrails


def _build_spark(app_name: str = "experiment-offline") -> SparkSession:
    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def _hash_to_bucket(user_id: str, seed: int) -> float:
    digest = hashlib.sha256(f"{user_id}:{seed}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def _assign_variant(frame: pd.DataFrame, seed: int, ratio: float) -> pd.DataFrame:
    assignments = frame["user_id"].astype(str).apply(
        lambda uid: "treatment" if _hash_to_bucket(uid, seed) < ratio else "control"
    )
    frame = frame.copy()
    frame["variant"] = assignments
    return frame


def _aggregate_metrics(frame: pd.DataFrame) -> Dict[str, ExperimentMetrics]:
    metrics: Dict[str, ExperimentMetrics] = {}
    for variant, bucket in frame.groupby("variant"):
        impressions = len(bucket)
        clicks = (bucket["event_type"] == "click").sum()
        orders = (bucket["event_type"] == "purchase").sum()
        atc = (bucket["event_type"] == "add_to_cart").sum()
        latency_samples = bucket["latency_ms"].dropna().to_numpy(dtype=float)
        errors = (bucket["event_type"] == "error").sum()
        metrics[variant] = ExperimentMetrics.from_counts(
            impressions=impressions,
            clicks=int(clicks),
            orders=int(orders),
            add_to_carts=int(atc),
            latency_samples_ms=latency_samples,
            errors=int(errors),
        )
    return metrics


def run_offline_eval(
    *,
    config: ExperimentConfig,
    clickstream_path: str,
    output_path: Path,
) -> Dict[str, float | Dict[str, bool]]:
    spark = _build_spark()
    try:
        df = (
            spark.read.format("delta")
            .load(clickstream_path)
            .select("user_id", "session_id", "item_id", "event_type", "latency_ms")
        )
        pdf = df.toPandas()
    finally:
        spark.stop()

    if len(pdf) < config.experiment.min_sample_size:
        raise ValueError(
            f"Need at least {config.experiment.min_sample_size} events for evaluation"
        )

    assigned = _assign_variant(
        pdf,
        seed=config.experiment.bucket_seed,
        ratio=config.experiment.treatment_ratio,
    )
    metrics = _aggregate_metrics(assigned)
    if "treatment" not in metrics or "control" not in metrics:
        raise RuntimeError("Missing treatment/control buckets in aggregated metrics")

    guardrail_results = evaluate_guardrails(
        config, treatment=metrics["treatment"], control=metrics["control"]
    )

    summary = {
        "ctr_treatment": metrics["treatment"].ctr,
        "ctr_control": metrics["control"].ctr,
        "conversion_treatment": metrics["treatment"].conversion_rate,
        "conversion_control": metrics["control"].conversion_rate,
        "latency_p95_treatment": metrics["treatment"].latency_p95_ms,
        "latency_p95_control": metrics["control"].latency_p95_ms,
        "guardrails": guardrail_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline A/B experiment evaluator")
    parser.add_argument(
        "--config",
        type=str,
        default="config/experiment.yaml",
        help="Experiment configuration YAML",
    )
    parser.add_argument(
        "--clickstream-delta",
        type=str,
        default="data/delta/clickstream",
        help="Path to clickstream Delta table",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/experiments/offline_eval.json",
        help="Where to dump evaluation summary",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = load_experiment_config(args.config)
    output_path = Path(args.output)
    run_offline_eval(
        config=config,
        clickstream_path=args.clickstream_delta,
        output_path=output_path,
    )


if __name__ == "__main__":
    main()

