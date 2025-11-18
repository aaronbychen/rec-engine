from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from feast import FileSource

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"

clickstream_source = FileSource(
    name="clickstream_delta",
    path=str(DATA_ROOT / "delta" / "clickstream"),
    timestamp_field="event_timestamp",
)

session_features_source = FileSource(
    name="session_features_delta",
    path=str(DATA_ROOT / "delta" / "session_features"),
    timestamp_field="updated_at",
)

user_profile_source = FileSource(
    name="user_profile_delta",
    path=str(DATA_ROOT / "delta" / "user_profile"),
    timestamp_field="updated_at",
)

catalog_source = FileSource(
    name="catalog_delta",
    path=str(DATA_ROOT / "delta" / "catalog"),
    timestamp_field="updated_at",
)

