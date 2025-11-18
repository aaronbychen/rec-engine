from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Iterable

import redis
from pyspark.sql import DataFrame, functions as F


@dataclass
class RedisSinkConfig:
    host: str
    port: int
    db: int
    ttl_seconds: int
    key_prefix: str


class RedisFeatureSink:
    """
    Helper that batches per-session feature payloads into Redis.
    """

    def __init__(self, config: RedisSinkConfig) -> None:
        self._config = config
        self._pool = redis.ConnectionPool(
            host=config.host,
            port=config.port,
            db=config.db,
            decode_responses=True,
        )

    def write_partition(self, rows: Iterable[dict]) -> None:
        client = redis.Redis(connection_pool=self._pool)
        pipe = client.pipeline(transaction=False)
        for row in rows:
            session_id = row["session_id"]
            key = f"{self._config.key_prefix}:{session_id}"
            pipe.hset(key, mapping=row)
            if self._config.ttl_seconds > 0:
                pipe.expire(key, self._config.ttl_seconds)
        pipe.execute()

    def batch_writer(self) -> Callable[[DataFrame, int], None]:
        def _write(df: DataFrame, _: int) -> None:
            serialized = (
                df.coalesce(8)
                .select(
                    "session_id",
                    F.col("event_count").cast("string").alias("event_count"),
                    F.col("last_event_ts").cast("string").alias("last_event_ts"),
                    "last_event_type",
                    "last_item_id",
                    F.to_json("event_types").alias("event_types"),
                    F.to_json("recent_item_ids").alias("recent_item_ids"),
                    F.col("updated_at").cast("string").alias("updated_at"),
                )
                .toJSON()
            )

            def _deserialize(partition: Iterable[str]):
                for payload in partition:
                    yield json.loads(payload)

            (
                serialized.rdd.mapPartitions(_deserialize)
                .foreachPartition(self.write_partition)
            )

        return _write

