from __future__ import annotations

from pyspark.sql.types import (
    ArrayType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)


def clickstream_schema() -> StructType:
    return StructType(
        [
            StructField("event_id", StringType(), False),
            StructField("session_id", StringType(), False),
            StructField("user_id", StringType(), True),
            StructField("item_id", StringType(), True),
            StructField("event_type", StringType(), False),
            StructField("referrer", StringType(), True),
            StructField("device", StringType(), True),
            StructField("channel", StringType(), True),
            StructField("price", DoubleType(), True),
            StructField("currency", StringType(), True),
            StructField("event_timestamp", TimestampType(), False),
        ]
    )


def catalog_schema() -> StructType:
    return StructType(
        [
            StructField("item_id", StringType(), False),
            StructField("title", StringType(), False),
            StructField("brand", StringType(), True),
            StructField("category_path", ArrayType(StringType()), True),
            StructField("price", DoubleType(), True),
            StructField("inventory", IntegerType(), True),
            StructField("updated_at", TimestampType(), False),
        ]
    )


def user_profile_schema() -> StructType:
    return StructType(
        [
            StructField("user_id", StringType(), False),
            StructField("age_bucket", StringType(), True),
            StructField("loyalty_tier", StringType(), True),
            StructField("country", StringType(), True),
            StructField("lifetime_value", DoubleType(), True),
            StructField("updated_at", TimestampType(), False),
        ]
    )

