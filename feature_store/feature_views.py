from __future__ import annotations

from datetime import timedelta

from feast import Field, FeatureView
from feast.types import Array, Float32, Int64, String

from . import data_sources
from .entities import item, session, user

user_profile_view = FeatureView(
    name="user_profile_features",
    entities=[user],
    ttl=timedelta(days=1),
    schema=[
        Field(name="loyalty_tier", dtype=String),
        Field(name="country", dtype=String),
        Field(name="age_bucket", dtype=String),
        Field(name="lifetime_value", dtype=Float32),
    ],
    online=True,
    source=data_sources.user_profile_source,
)

session_feature_view = FeatureView(
    name="session_aggregates",
    entities=[session],
    ttl=timedelta(hours=1),
    schema=[
        Field(name="event_count", dtype=Int64),
        Field(name="last_event_type", dtype=String),
        Field(name="last_item_id", dtype=String),
        Field(name="event_types", dtype=Array(String)),
        Field(name="recent_item_ids", dtype=Array(String)),
    ],
    online=True,
    source=data_sources.session_features_source,
)

item_catalog_view = FeatureView(
    name="item_catalog_features",
    entities=[item],
    ttl=timedelta(days=7),
    schema=[
        Field(name="brand", dtype=String),
        Field(name="category_path", dtype=Array(String)),
        Field(name="price", dtype=Float32),
        Field(name="inventory", dtype=Int64),
    ],
    online=True,
    source=data_sources.catalog_source,
)

