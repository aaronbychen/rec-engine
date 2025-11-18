from __future__ import annotations

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession, functions as F

from .feature_engineering import derive_features


def _load_delta(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.format("delta").load(path)


def _to_pandas(df: DataFrame) -> pd.DataFrame:
    return df.toPandas()


def _prepare_interactions(
    click_df: pd.DataFrame, catalog_df: pd.DataFrame, negative_ratio: int, seed: int
) -> pd.DataFrame:
    positives = click_df[["session_id", "user_id", "item_id"]].copy()
    positives["label"] = 1.0

    if negative_ratio <= 0:
        return positives

    catalog_items = (
        catalog_df["item_id"].dropna().astype(str).unique().tolist()
    )
    if not catalog_items:
        raise ValueError("Catalog Delta table is empty; cannot generate negatives.")

    rng = np.random.default_rng(seed)
    neg = positives.loc[positives.index.repeat(negative_ratio)].copy()
    neg["item_id"] = rng.choice(catalog_items, size=len(neg))
    neg["label"] = 0.0

    return pd.concat([positives, neg], ignore_index=True)


def _clean_session_frame(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    working["event_types"] = working["event_types"].apply(
        lambda val: val if isinstance(val, list) else []
    )
    working["recent_item_ids"] = working["recent_item_ids"].apply(
        lambda val: val if isinstance(val, list) else []
    )
    return working


def prepare_ranker_dataframe(
    spark: SparkSession,
    *,
    clickstream_path: str,
    session_features_path: str,
    user_profile_path: str,
    catalog_path: str,
    negative_ratio: int,
    seed: int,
) -> pd.DataFrame:
    clickstream_df = _load_delta(spark, clickstream_path).select(
        "session_id", "user_id", "item_id", "event_type", "event_timestamp"
    )
    pandas_clicks = _to_pandas(
        clickstream_df.filter(
            F.col("user_id").isNotNull()
            & F.col("item_id").isNotNull()
            & (F.length("session_id") > 0)
        )
    )
    if pandas_clicks.empty:
        raise ValueError("No interactions found for ranker training.")

    catalog_pd = _to_pandas(
        _load_delta(spark, catalog_path).select(
            "item_id", "brand", "price", "inventory"
        )
    )
    sessions_pd = _clean_session_frame(
        _to_pandas(_load_delta(spark, session_features_path))
    )
    user_pd = _to_pandas(_load_delta(spark, user_profile_path))

    interactions = _prepare_interactions(
        pandas_clicks, catalog_pd, negative_ratio=negative_ratio, seed=seed
    )

    merged = (
        interactions.merge(
            sessions_pd[
                [
                    "session_id",
                    "event_count",
                    "event_types",
                    "last_event_type",
                    "last_item_id",
                    "recent_item_ids",
                ]
            ],
            on="session_id",
            how="left",
        )
        .merge(
            user_pd[
                [
                    "user_id",
                    "loyalty_tier",
                    "country",
                    "age_bucket",
                    "lifetime_value",
                ]
            ],
            on="user_id",
            how="left",
        )
        .merge(
            catalog_pd[
                [
                    "item_id",
                    "brand",
                    "price",
                    "inventory",
                ]
            ],
            on="item_id",
            how="left",
        )
    )

    feature_ready = derive_features(merged)
    return feature_ready

