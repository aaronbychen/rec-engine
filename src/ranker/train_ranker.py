from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from .config import RankerConfig, load_ranker_config
from .data import prepare_ranker_dataframe
from .feature_engineering import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    FeatureEncoder,
)


def _build_spark(app_name: str = "ranker-trainer") -> SparkSession:
    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def _train_model(config: RankerConfig) -> Dict[str, float]:
    spark = _build_spark()
    try:
        df = prepare_ranker_dataframe(
            spark,
            clickstream_path=str(config.data.clickstream_delta),
            session_features_path=str(config.data.session_features_delta),
            user_profile_path=str(config.data.user_profile_delta),
            catalog_path=str(config.data.catalog_delta),
            negative_ratio=config.data.negative_ratio,
            seed=config.model.seed,
        )
    finally:
        spark.stop()

    encoder = FeatureEncoder(CATEGORICAL_FEATURES)
    encoder.fit(df)
    encoded_df = encoder.transform(df)

    feature_columns = list(NUMERIC_FEATURES) + list(encoder.categorical_features)
    X = encoded_df[feature_columns]
    y = encoded_df["label"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=config.model.seed, stratify=y
    )

    model = XGBClassifier(
        max_depth=config.model.max_depth,
        learning_rate=config.model.learning_rate,
        n_estimators=config.model.n_estimators,
        subsample=config.model.subsample,
        colsample_bytree=config.model.colsample_bytree,
        reg_lambda=config.model.reg_lambda,
        reg_alpha=config.model.reg_alpha,
        tree_method=config.model.tree_method,
        random_state=config.model.seed,
        objective="binary:logistic",
        eval_metric="auc",
        n_jobs=4,
    )
    model.fit(X_train, y_train)

    val_preds = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, val_preds)

    config.output.model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(config.output.model_path))

    metadata = {
        "feature_columns": feature_columns,
        "categorical_mappings": encoder.to_json(),
        "categorical_features": list(encoder.categorical_features),
        "numeric_features": list(NUMERIC_FEATURES),
    }
    config.output.feature_metadata.parent.mkdir(parents=True, exist_ok=True)
    with config.output.feature_metadata.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return {"val_auc": float(auc)}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train XGBoost ranking model")
    parser.add_argument(
        "--config",
        type=str,
        default="config/ranker.yaml",
        help="Path to ranker YAML configuration",
    )
    parser.add_argument(
        "--metrics-out",
        type=str,
        default="artifacts/ranker/metrics.json",
        help="Where to write evaluation metrics",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = load_ranker_config(args.config)
    metrics = _train_model(config)

    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)


if __name__ == "__main__":
    main()

