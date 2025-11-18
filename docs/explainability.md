# Ranker Explainability

## Goal
Give product + trust teams visibility into why the ranking model surfaces a result by exposing the largest positive contributors per request.

## Components
- `artifacts/ranker/feature_metadata.json` – emitted during training with ordered `feature_columns`; used to align contributions with feature names.
- `src/explainability/generate_explanations.py` – CLI/utility that loads the trained XGBoost booster and computes per-feature contributions via `pred_contribs=True`.
- `src/explainability/attribution.py` – helper functions used by the CLI (can be imported by online services or notebooks).

## Usage
1. Produce a dataset of rows you wish to explain (`CSV` or `Parquet`) that includes `user_id`, `session_id`, `item_id`, and every feature listed in `feature_columns`.
2. Run:
   ```bash
   python -m src.explainability.generate_explanations \
     --feature-metadata artifacts/ranker/feature_metadata.json \
     --model-path artifacts/ranker/xgb_ranker.json \
     --input data/samples/ranker_features.parquet \
     --output artifacts/explainability/sample.json \
     --top-k 5
   ```
3. Inspect the JSON output – each record includes the request identifiers, optional model score, and `top_features` with contribution magnitudes (positive boosts ranking, negative hurts). Embed these snippets into CX tools or store in analytics for debugging.

## Integrating Online
- Import `explain_examples` and call it on the same feature matrix that the ranker sees before scoring.
- Persist explanations alongside logging events for human review.
- For customer-facing surfacing, map feature names to friendly strings (e.g., `recent_item_hit` → "Recently viewed items").

## Extensibility
- Add SHAP value comparisons for contrastive explanations, or aggregate contributions across sessions to produce feature importance dashboards.
- Combine with LaunchDarkly flag metadata so PMs can filter explanations by experiment variant.

