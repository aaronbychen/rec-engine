# Recommendation Engine Technical Document

## Objective
- Provide personalized product discovery via two-stage retrieval + ranking pipeline for e-commerce with over 10M historical interactions.
- Achieve low-latency online inference (p99 ≤ 9 ms @ ≥ 1.2k RPS) while maintaining data privacy by keeping training and evaluation local.

## Success Metrics
- Engagement lifts: +X% CTR, +Y% conversion, +Z% revenue per session vs control.
- System metrics: recall@100 ≥ 0.35, NDCG@10 ≥ 0.28, TorchServe p99 latency ≤ 9 ms, Spark streaming lag ≤ 1 s.
- Ops metrics: 99.9% availability, ≤ 0.5% failed recommendation requests, automated nightly retrains ≥ 95% success.

## Core Stack
- Offline/feature: PySpark on Spark Structured Streaming, Delta Lake storage, Redis feature cache.
- Modeling: PyTorch Two-Tower DNN (recall), Faiss ANN index, XGBoost/LGBM ranker.
- Serving: TorchScript models via TorchServe on Kubernetes, Faiss service, Redis, REST/gRPC gateway, Istio.
- Tooling: MLflow for experiment tracking, Feast for feature definitions, Airflow/Prefect for orchestration, Prometheus/Grafana for observability.

## Architecture Overview
1. **Data ingestion**: Clickstream, product catalog, and user profile updates flow into Kafka. Spark Structured Streaming consumes into Bronze/Silver Delta tables; 1 s micro-batches compute per-session aggregates and publish to Redis and the feature store.
2. **Feature store**: Offline store in Delta Lake; online cache in Redis keyed by user/session. Feast definitions ensure parity.
3. **Recall stage**: Two-Tower DNN (user/item towers) trained on implicit feedback. User embeddings generated online using latest session features; Faiss IVF-PQ index stores item embeddings. ANN search returns top-K (~500) candidates within 2 ms.
4. **Ranking stage**: Feature join (user, item, context, real-time signals) pulled from Redis/feature store. XGBoost ranker scores candidates; calibrated outputs feed business rules (diversity, inventory).
5. **Serving layer**: TorchServe handles user tower and ranker ensemble endpoints, sidecar Faiss service, Redis, and policy layer deployed as Kubernetes microservices.
6. **Monitoring**: Elastic/log pipeline and Prometheus scrape TorchServe, Spark, Redis, Kubernetes. Feature drift and model quality dashboards plus alerting (PagerDuty).

## Data & Feature Strategy
- Clickstream schema: session_id, user_id, item_id, event_type, timestamp, context (device, channel, campaign).
- Product catalog: item metadata, embeddings from NLP/vision models.
- Feature sets: long-term user preferences, short-term session intents, item popularity, price elasticity, co-view counts.
- Streaming enrichment: windowed metrics (last 5 clicks, dwell time), session intents via lightweight NLP.
- Privacy: PII hashed, data retention policies, role-based access via Lakehouse.

## Modeling Details
- **Two-Tower DNN**:
  - Embeddings: 128-dim for user/item categorical fields; numeric features normalized.
  - Loss: sampled softmax / BPR with in-batch negatives.
  - Training: Distributed DataParallel on 4×A100, mixed precision, cosine LR schedule.
  - Evaluation: Recall@K, embedding drift metrics; periodic Faiss reindexing.
- **Faiss index**:
  - IVF-PQ or HNSW depending on accuracy/latency; offline build nightly, incremental refresh hourly.
- **Ranker (XGBoost)**:
  - Input: union of candidate, user, context features plus ANN similarity score.
  - Objective: pairwise ranking; handles missing with default direction.
  - Calibration: isotonic regression; fairness constraints (category caps).
- **Fallbacks**: Popularity-based backups, rule-driven merchandising.

## Pipelines
- **Batch training**: Airflow DAG pulls daily snapshots, materializes features, trains towers and ranker, runs validation, pushes artifacts to MLflow Model Registry; triggers canary deploy via Argo Rollouts.
- **Streaming features**: Spark Structured Streaming job (1 s trigger) updates Redis, writes checkpoints to S3/ADLS, handles late data with watermarking.
- **Reindexing**: Faiss rebuild job scheduled post tower training; uses asynchronous swap to avoid downtime.

## Serving & Infrastructure
- Kubernetes cluster (AKS/EKS): autoscaled TorchServe pods, Faiss microservice, Redis (HA via Redis Enterprise or AWS Elasticache), API gateway.
- TorchServe config: REST/gRPC endpoints, model versioning, custom preprocess handlers for feature lookups.
- Horizontal Pod Autoscaler tied to CPU/GPU/memory metrics; cluster autoscaler ensures GPU nodes available.
- CI/CD: GitHub Actions runs unit/integration tests, builds containers, performs security scans, and deploys via Helm.

## Observability & QA
- Metrics: TorchServe latency/throughput, GPU utilization, Redis hit rate, Spark streaming lag.
- Logs: Structured JSON via Fluent Bit into Elastic.
- Quality: Shadow traffic for new models, offline A/B simulator, online experimentation via feature-flag platform.
- Alerting: Recommendation error rate, Redis miss spikes, streaming job delays.

## Security & Compliance
- Secrets stored in Vault/KMS; Kubernetes sealed secrets.
- Data encrypted at rest and in transit (TLS everywhere).
- Access controls: IAM roles per service, audit logging.
- Compliance: GDPR deletion workflows, consent tracking.

## Risks & Mitigations
- Feature training/serving skew → enforce Feast definitions and unit tests.
- Latency spikes from Redis/Faiss → set budgets, autoscale, warm caches.
- Model drift → weekly monitoring, automatic retrain triggers.
- Cost overruns → autoscale policies, spot instances for training.

## Roadmap / Next Steps
1. Prototype data ingestion and feature store definitions.
2. Build minimal Two-Tower plus Faiss pipeline, validate recall metrics.
3. Implement ranker training and feature join service.
4. Stand up TorchServe and Kubernetes deployment with observability.
5. Launch A/B test with guardrails; iterate on features/business rules.
6. Extend with personalization explainability and on-device caching.

