from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .attribution import explain_examples, load_feature_metadata, load_ranker


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate per-example feature attributions for the ranker"
    )
    parser.add_argument(
        "--feature-metadata",
        type=str,
        default="artifacts/ranker/feature_metadata.json",
        help="Path to feature metadata file emitted by ranker training",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="artifacts/ranker/xgb_ranker.json",
        help="Path to XGBoost model JSON",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="CSV or Parquet file containing feature rows to explain",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/explainability/explanations.json",
        help="Path to write explanation payload",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top contributing features to keep per example",
    )
    return parser.parse_args()


def _load_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def main() -> None:
    args = _parse_args()
    feature_meta = load_feature_metadata(Path(args.feature_metadata))
    feature_columns = feature_meta["feature_columns"]

    booster = load_ranker(Path(args.model_path))
    frame = _load_frame(Path(args.input))
    explanations = explain_examples(
        booster, frame, feature_columns=feature_columns, top_k=args.top_k
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(explanations, handle, indent=2)


if __name__ == "__main__":
    main()

