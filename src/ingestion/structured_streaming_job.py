from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

from delta import configure_spark_with_delta_pip
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.streaming import StreamingQuery

from .config import IngestionConfig, load_config
from .redis_sink import RedisFeatureSink, RedisSinkConfig
from .schemas import catalog_schema, clickstream_schema, user_profile_schema


def _build_spark_session(config: IngestionConfig) -> SparkSession:
    builder = (
        SparkSession.builder.appName(config.spark.app_name)
        .config("spark.sql.shuffle.partitions", config.spark.shuffle_partitions)
        .config("spark.sql.streaming.forceDeleteTempCheckpointLocation", True)
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def _read_kafka_stream(
    spark: SparkSession, topic: str, conf: IngestionConfig, schema
) -> DataFrame:
    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", conf.kafka.bootstrap_servers)
        .option("subscribe", topic)
        .option("startingOffsets", "latest")
        .option("kafka.session.timeout.ms", conf.kafka.session_timeout_ms)
        .load()
    )
    parsed = (
        raw.selectExpr("CAST(value AS STRING) as json")
        .select(F.from_json("json", schema).alias("payload"))
        .select("payload.*")
    )
    return parsed


def _write_to_delta(df: DataFrame, path: Path, checkpoint: Path) -> StreamingQuery:
    return (
        df.writeStream.format("delta")
        .outputMode("append")
        .option("checkpointLocation", str(checkpoint))
        .start(str(path))
    )


def _session_feature_frame(clickstream_df: DataFrame) -> DataFrame:
    return (
        clickstream_df.withWatermark("event_timestamp", "2 minutes")
        .groupBy("session_id")
        .agg(
            F.count("*").alias("event_count"),
            F.max("event_timestamp").alias("last_event_ts"),
            F.sort_array(F.collect_set("event_type")).alias("event_types"),
            F.last("event_type", True).alias("last_event_type"),
            F.last("item_id", True).alias("last_item_id"),
            F.slice(F.reverse(F.collect_list("item_id")), 1, 5).alias(
                "recent_item_ids"
            ),
        )
        .withColumn("updated_at", F.current_timestamp())
    )


def _write_session_features_to_redis(
    df: DataFrame, config: IngestionConfig
) -> StreamingQuery:
    redis_sink = RedisFeatureSink(
        RedisSinkConfig(
            host=config.redis.host,
            port=config.redis.port,
            db=config.redis.db,
            ttl_seconds=config.redis.ttl_seconds,
            key_prefix=config.feature_store.redis_prefix,
        )
    )
    checkpoint = config.checkpoint_root / "redis_session_features"
    return (
        df.writeStream.outputMode("update")
        .foreachBatch(redis_sink.batch_writer())
        .option("checkpointLocation", str(checkpoint))
        .start()
    )


def _ensure_paths(config: IngestionConfig) -> None:
    config.delta_base_path.mkdir(parents=True, exist_ok=True)
    config.checkpoint_root.mkdir(parents=True, exist_ok=True)


def run_ingestion(config: IngestionConfig) -> Dict[str, StreamingQuery]:
    _ensure_paths(config)
    spark = _build_spark_session(config)

    clickstream = _read_kafka_stream(
        spark, config.kafka.topics["clickstream"], config, clickstream_schema()
    )

    catalog = _read_kafka_stream(
        spark, config.kafka.topics["catalog"], config, catalog_schema()
    )

    user_profile = _read_kafka_stream(
        spark, config.kafka.topics["user_profile"], config, user_profile_schema()
    )

    delta_root = config.delta_base_path
    checkpoint_root = config.checkpoint_root

    queries: Dict[str, StreamingQuery] = {}
    queries["clickstream_raw"] = _write_to_delta(
        clickstream,
        delta_root / "clickstream",
        checkpoint_root / "clickstream_raw",
    )
    queries["catalog"] = _write_to_delta(
        catalog,
        delta_root / "catalog",
        checkpoint_root / "catalog",
    )
    queries["user_profile"] = _write_to_delta(
        user_profile,
        delta_root / "user_profile",
        checkpoint_root / "user_profile",
    )

    session_features = _session_feature_frame(clickstream)
    queries["session_features_delta"] = _write_to_delta(
        session_features,
        delta_root / "session_features",
        checkpoint_root / "session_features",
    )
    queries["session_features_redis"] = _write_session_features_to_redis(
        session_features, config
    )

    return queries


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rec Engine ingestion prototype")
    parser.add_argument(
        "--config",
        type=str,
        default="config/ingestion.yaml",
        help="Path to ingestion YAML configuration file",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = load_config(args.config)
    queries = run_ingestion(config)
    for name, query in queries.items():
        print(f"{name} -> {query.id}")
    for query in queries.values():
        query.awaitTermination()


if __name__ == "__main__":
    main()

