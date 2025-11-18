from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from feast import FeatureService, FeatureStore
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel

from ..ranker.feature_engineering import FeatureEncoder, derive_features

DEFAULT_METADATA_PATH = Path("artifacts/ranker/feature_metadata.json")
DEFAULT_FEATURE_SERVICE = "recommendation_service"

FEATURE_KEY_MAP = {
    "session_aggregates__event_count": "event_count",
    "session_aggregates__event_types": "event_types",
    "session_aggregates__last_event_type": "last_event_type",
    "session_aggregates__last_item_id": "last_item_id",
    "session_aggregates__recent_item_ids": "recent_item_ids",
    "user_profile_features__loyalty_tier": "loyalty_tier",
    "user_profile_features__country": "country",
    "user_profile_features__age_bucket": "age_bucket",
    "user_profile_features__lifetime_value": "lifetime_value",
    "item_catalog_features__brand": "brand",
    "item_catalog_features__price": "price",
    "item_catalog_features__inventory": "inventory",
}

REQUEST_COUNTER = Counter(
    "feature_join_requests_total",
    "Total feature join requests by endpoint",
    ["endpoint"],
)
ERROR_COUNTER = Counter(
    "feature_join_request_errors_total",
    "Errored feature join requests by endpoint",
    ["endpoint"],
)
LATENCY_HIST = Histogram(
    "feature_join_request_latency_seconds",
    "Feature join handler latency in seconds",
    ["endpoint"],
)


class FeatureJoinRequest(BaseModel):
    user_id: str
    session_id: str
    item_ids: List[str]


class FeatureVector(BaseModel):
    item_id: str
    values: List[float]


class FeatureJoinResponse(BaseModel):
    vectors: List[FeatureVector]


def _load_metadata(path: Path) -> tuple[FeatureEncoder, List[str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Feature metadata not found at {path}. Train the ranker first."
        )
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    encoder = FeatureEncoder.from_json(
        payload["categorical_mappings"], payload["categorical_features"]
    )
    return encoder, payload["feature_columns"]


def _load_feast(repo_path: Path) -> tuple[FeatureStore, FeatureService]:
    store = FeatureStore(repo_path=str(repo_path))
    service = store.get_feature_service(DEFAULT_FEATURE_SERVICE)
    return store, service


def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for source, target in FEATURE_KEY_MAP.items():
        if source in result:
            result[target] = result[source]
    return result


def _build_payload(
    request: FeatureJoinRequest,
    store: FeatureStore,
    service: FeatureService,
) -> pd.DataFrame:
    entity_rows = [
        {
            "user_id": request.user_id,
            "session_id": request.session_id,
            "item_id": item_id,
        }
        for item_id in request.item_ids
    ]
    online_features = store.get_online_features(
        features=service,
        entity_rows=entity_rows,
    ).to_dict()

    frame = _rename_columns(pd.DataFrame(online_features))
    frame["user_id"] = request.user_id
    frame["session_id"] = request.session_id
    frame["item_id"] = request.item_ids
    return frame


def build_app() -> FastAPI:
    metadata_path = Path(
        os.getenv("RANKER_FEATURE_METADATA", DEFAULT_METADATA_PATH)
    ).resolve()
    repo_path = Path(os.getenv("FEAST_REPO_PATH", "feature_store")).resolve()

    encoder, feature_columns = _load_metadata(metadata_path)
    store, service = _load_feast(repo_path)

    app = FastAPI(title="Feature Join Service", version="0.1.0")

    @app.get("/healthz")
    def healthcheck() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/features", response_model=FeatureJoinResponse)
    def fetch_features(payload: FeatureJoinRequest) -> FeatureJoinResponse:
        endpoint = "features"
        REQUEST_COUNTER.labels(endpoint=endpoint).inc()
        with LATENCY_HIST.labels(endpoint=endpoint).time():
            try:
                raw = _build_payload(payload, store, service)
                enriched = derive_features(raw)
                encoded = encoder.transform(enriched)
                missing = [col for col in feature_columns if col not in encoded.columns]
                if missing:
                    raise HTTPException(
                        status_code=500,
                        detail=f"Missing features {missing}; check ingestion/materialization.",
                    )

                vectors = [
                    FeatureVector(
                        item_id=item_id,
                        values=list(
                            map(float, encoded.loc[idx, feature_columns].tolist())
                        ),
                    )
                    for idx, item_id in enumerate(payload.item_ids)
                ]
                return FeatureJoinResponse(vectors=vectors)
            except HTTPException:
                ERROR_COUNTER.labels(endpoint=endpoint).inc()
                raise
            except Exception as exc:  # pylint: disable=broad-except
                ERROR_COUNTER.labels(endpoint=endpoint).inc()
                raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = build_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.services.feature_join_service:app", host="0.0.0.0", port=8080)

