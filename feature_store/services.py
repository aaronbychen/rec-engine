from __future__ import annotations

from feast import FeatureService

from .feature_views import item_catalog_view, session_feature_view, user_profile_view

recommendation_service = FeatureService(
    name="recommendation_service",
    features=[user_profile_view, session_feature_view, item_catalog_view],
    tags={"team": "rec-engineering", "stage": "prototype"},
)

