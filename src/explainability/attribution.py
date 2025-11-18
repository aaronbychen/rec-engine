from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import xgboost as xgb


@dataclass(frozen=True)
class ExplanationRequest:
    features: pd.DataFrame
    feature_columns: List[str]
    top_k: int


def load_feature_metadata(path: Path) -> Dict[str, List[str]]:
    with path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    return {
        "feature_columns": meta["feature_columns"],
        "categorical_features": meta.get("categorical_features", []),
        "numeric_features": meta.get("numeric_features", []),
    }


def load_ranker(model_path: Path) -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(str(model_path))
    return booster


def _predict_contributions(
    booster: xgb.Booster, frame: pd.DataFrame
) -> np.ndarray:
    dmatrix = xgb.DMatrix(frame)
    contribs = booster.predict(dmatrix, pred_contribs=True)
    return contribs


def explain_examples(
    booster: xgb.Booster,
    frame: pd.DataFrame,
    feature_names: List[str],
    top_k: int = 5,
) -> List[Dict[str, object]]:
    if frame.empty:
        return []

    contributions = _predict_contributions(booster, frame[feature_names])
    explanations: List[Dict[str, object]] = []
    for idx, row in frame.iterrows():
        contrib_row = contributions[idx][:-1]  # last column is bias term
        tuples = list(zip(feature_names, contrib_row))
        tuples.sort(key=lambda x: abs(x[1]), reverse=True)
        top_features = [
            {
                "feature": name,
                "feature_value": row.get(name),
                "contribution": float(value),
            }
            for name, value in tuples[:top_k]
        ]
        explanations.append(
            {
                "session_id": row.get("session_id"),
                "user_id": row.get("user_id"),
                "item_id": row.get("item_id"),
                "score": float(row.get("score", np.nan)),
                "top_features": top_features,
            }
        )
    return explanations

