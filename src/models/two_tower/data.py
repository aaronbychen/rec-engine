from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession, functions as F
from torch.utils.data import Dataset


class InteractionDataset(Dataset):
    def __init__(
        self,
        user_indices: np.ndarray,
        item_indices: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        assert len(user_indices) == len(item_indices) == len(labels)
        self.user_indices = user_indices.astype(np.int64)
        self.item_indices = item_indices.astype(np.int64)
        self.labels = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[int, int, float]:
        return (
            int(self.user_indices[idx]),
            int(self.item_indices[idx]),
            float(self.labels[idx]),
        )


@dataclass(frozen=True)
class EncodedTrainingData:
    dataset: InteractionDataset
    user_ids: List[str]
    item_ids: List[str]


def _load_clickstream(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.format("delta").load(path)


def _filter_interactions(df: DataFrame) -> DataFrame:
    return (
        df.filter(F.col("user_id").isNotNull() & F.col("item_id").isNotNull())
        .filter(F.length("user_id") > 0)
        .filter(F.length("item_id") > 0)
        .select("user_id", "item_id", "event_type", "event_timestamp")
    )


def _to_pandas(df: DataFrame) -> pd.DataFrame:
    return df.toPandas()


def _encode_entities(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    user_indices, user_uniques = pd.factorize(df["user_id"].astype(str))
    item_indices, item_uniques = pd.factorize(df["item_id"].astype(str))
    return user_indices, item_indices, list(user_uniques), list(item_uniques)


def _load_catalog_items(spark: SparkSession, path: str) -> List[str]:
    catalog_df = (
        spark.read.format("delta").load(path).select("item_id").where(F.col("item_id").isNotNull()).distinct()
    )
    if catalog_df.rdd.isEmpty():
        return []
    catalog_pd = catalog_df.toPandas()
    return catalog_pd["item_id"].astype(str).tolist()


def _augment_item_ids(
    base_items: List[str], spark: SparkSession, catalog_path: str | None
) -> List[str]:
    if not catalog_path:
        return base_items

    catalog_items = _load_catalog_items(spark, catalog_path)
    existing = set(base_items)
    extras = [item for item in catalog_items if item not in existing]
    return base_items + extras


def _generate_samples(
    user_indices: np.ndarray,
    item_indices: np.ndarray,
    num_items: int,
    negative_samples: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    positives = np.ones_like(user_indices, dtype=np.float32)
    neg_user = np.repeat(user_indices, negative_samples)
    neg_item = rng.integers(0, num_items, size=len(neg_user), dtype=np.int64)
    neg_labels = np.zeros_like(neg_user, dtype=np.float32)

    user_all = np.concatenate([user_indices, neg_user])
    item_all = np.concatenate([item_indices, neg_item])
    labels = np.concatenate([positives, neg_labels])
    return user_all, item_all, labels


def prepare_training_data(
    spark: SparkSession,
    clickstream_path: str,
    catalog_path: str | None,
    negative_samples: int,
    seed: int,
) -> EncodedTrainingData:
    clickstream_df = _filter_interactions(_load_clickstream(spark, clickstream_path))
    pandas_df = _to_pandas(clickstream_df)

    if pandas_df.empty:
        raise ValueError(
            "Clickstream Delta table is empty. Run the ingestion pipeline first."
        )

    user_idx, item_idx, user_ids, item_ids = _encode_entities(pandas_df)
    item_ids = _augment_item_ids(item_ids, spark, catalog_path)

    user_all, item_all, labels = _generate_samples(
        user_idx,
        item_idx,
        num_items=len(item_ids),
        negative_samples=negative_samples,
        seed=seed,
    )

    dataset = InteractionDataset(user_all, item_all, labels)
    return EncodedTrainingData(dataset=dataset, user_ids=user_ids, item_ids=item_ids)

