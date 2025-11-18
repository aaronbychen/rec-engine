from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "event_count",
    "session_unique_events",
    "recent_item_hit",
    "lifetime_value",
    "price",
    "inventory",
]

CATEGORICAL_FEATURES = [
    "last_event_type",
    "last_item_id",
    "loyalty_tier",
    "country",
    "age_bucket",
    "brand",
]


def _list_length(value: Iterable | float | str | None) -> int:
    if isinstance(value, (list, tuple)):
        return len(value)
    return 0


def _recent_hit(row: pd.Series) -> int:
    items = row.get("recent_item_ids")
    if isinstance(items, (list, tuple)):
        target = row.get("item_id")
        return int(target in items)
    return 0


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    working["session_unique_events"] = working["event_types"].apply(_list_length)
    working["recent_item_hit"] = working.apply(_recent_hit, axis=1)

    for column in NUMERIC_FEATURES:
        if column not in working:
            working[column] = 0
        working[column] = working[column].fillna(0)

    for column in CATEGORICAL_FEATURES:
        if column not in working:
            working[column] = "UNK"
        working[column] = working[column].fillna("UNK").astype(str)

    return working


@dataclass
class FeatureEncoder:
    categorical_features: Sequence[str] = field(
        default_factory=lambda: list(CATEGORICAL_FEATURES)
    )
    mappings: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "FeatureEncoder":
        for column in self.categorical_features:
            categories = (
                df[column].fillna("UNK").astype(str).astype("category").cat.categories
            )
            self.mappings[column] = {
                value: int(idx) for idx, value in enumerate(categories)
            }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        transformed = df.copy()
        for column in self.categorical_features:
            mapping = self.mappings.get(column, {})
            transformed[column] = (
                transformed[column]
                .fillna("UNK")
                .astype(str)
                .map(mapping)
                .fillna(-1)
                .astype(np.int32)
            )
        return transformed

    def to_json(self) -> Dict[str, Dict[str, int]]:
        return self.mappings

    @classmethod
    def from_json(
        cls, data: Dict[str, Dict[str, int]], categorical_features: Sequence[str] | None = None
    ) -> "FeatureEncoder":
        encoder = cls(categorical_features or list(data.keys()))
        encoder.mappings = {
            column: {key: int(value) for key, value in mapping.items()}
            for column, mapping in data.items()
        }
        return encoder

