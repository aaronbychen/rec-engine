# Experimentation & Guardrails

This guide explains how to launch and monitor the step‑5 guarded A/B test for the recommendation engine.

## Overview
1. **Bucketization** – Users are deterministically mapped into control vs treatment via a SHA256 hash seeded from `config/experiment.yaml`. This ensures sticky assignments for both online requests and offline simulation.
2. **Treatment** – Enables the new Two-Tower + ranker policy; control defaults to the legacy merchandising/rules engine. Feature flags/live rollout should be orchestrated via your traffic gateway (or LaunchDarkly/Amplitude Experiment) using the same bucket seed.
3. **Guardrails** – Minimum acceptable deltas/thresholds defined in `config/experiment.yaml` (CTR, conversion, add-to-cart, latency, error rate). Experiments auto-fail if any guardrail goes red.

## Offline Dress Rehearsal
Before shipping traffic, validate on historical clickstream data:
```bash
python -m src.experiments.offline_eval \
  --config config/experiment.yaml \
  --clickstream-delta data/delta/clickstream \
  --output artifacts/experiments/offline_eval.json
```
The script:
- Loads Delta clickstream data via Spark → Pandas
- Assigns treatment/control buckets
- Computes CTR, conversion, add-to-cart, latency p95, error rate
- Evaluates guardrails and writes a JSON summary (inspect `guardrails` for pass/fail flags)

## Online Telemetry
1. **Feature Flag** – Traffic router injects `experiment_variant` based on the shared hash function.
2. **Metrics Topic** – Emit per-request metrics (impressions, clicks, latency, errors) to `analytics.rec_engine_metrics.v1`. Ensure the message schema includes `variant`, `timestamp`, `session_id`, `user_id`, `outcome`.
3. **Streaming Aggregation** – Use Spark Structured Streaming (similar to the ingestion job) to roll up 1‑minute aggregates into Delta + Redis for dashboards. Store checkpoints under `data/checkpoints/experiments`.
4. **Dashboards** – Grafana panels should show cumulative CTR/conv deltas with confidence intervals, guardrail statuses, and ingestion lag vs SLA.

## Launch Playbook
| Phase | Treatment Traffic | Goals |
|-------|-------------------|-------|
| Dry run | 0% | Validate instrumentation, ensure guardrails compute |
| Canary | 10% | Monitor latency/error guardrails for 30 min |
| Ramp 1 | 25% | Confirm engagement signals trend green |
| Ramp 2 | 50% | Hold for ≥24h, evaluate guardrails |
| Full | 100% | Backfill learnings into new baseline |

Each ramp requires on-call approval and automated checks (see `evaluate_guardrails`). If any guardrail fails, rollback traffic to the previous safe percentage and open an incident.

## Extending Guardrails
- Update `config/experiment.yaml` with additional thresholds (e.g., `revenue_per_session_delta_min`) and extend `guardrails.py` to compute them.
- Add confidence-interval calculations (e.g., two-proportion z-test) for more statistical rigor.

## Next Steps
- Integrate with LaunchDarkly (SDK or REST) so the bucket assignment in services uses the exact same seed/ratio.
- Automate daily offline eval through CI (GitHub Actions) to prevent regressions before promoting a new model to treatment.

