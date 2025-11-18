# Recommendation Engine

A production-ready two-stage recommendation system (recall + ranking) for e-commerce platforms, built with PyTorch, Faiss, XGBoost, Spark, and Kubernetes.

## Architecture

- **Stage 1 (Recall)**: Two-Tower DNN trained on 10M+ interactions, deployed via TorchServe with Faiss ANN search
- **Stage 2 (Ranking)**: XGBoost ranker with feature engineering, served via FastAPI
- **Feature Store**: Feast-based online/offline feature store with Redis caching
- **Streaming**: Spark Structured Streaming for real-time feature aggregation
- **Deployment**: Kubernetes manifests with observability (Prometheus metrics)

## Quick Start

### Prerequisites

- Python 3.9+
- Spark 3.5+ (for ingestion and training)
- Redis (for online feature cache)
- Kafka (for streaming ingestion)
- Kubernetes cluster (for deployment)

### Setup

```bash
# Create virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1  # Windows PowerShell
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Training Pipeline

1. **Ingest data** (requires Kafka topics):
   ```bash
   spark-submit src/ingestion/structured_streaming_job.py --config config/ingestion.yaml
   ```

2. **Train Two-Tower recall model**:
   ```bash
   python -m src.models.train_two_tower --config config/training.yaml
   ```

3. **Train XGBoost ranker**:
   ```bash
   python -m src.ranker.train_ranker --config config/ranker.yaml
   ```

### Deployment

See `deploy/k8s/README.md` for Kubernetes deployment instructions.

## Project Structure

```
rec-engine/
├── config/              # YAML configuration files
├── src/
│   ├── ingestion/       # Spark streaming ingestion
│   ├── models/          # Two-Tower model training
│   ├── ranker/          # XGBoost ranker training
│   ├── services/        # Feature join API service
│   ├── experiments/     # A/B testing utilities
│   ├── explainability/  # Model explanation tools
│   └── cache/           # On-device cache generation
├── feature_store/       # Feast feature store definitions
├── torchserve/          # TorchServe handlers and config
├── deploy/k8s/          # Kubernetes manifests
└── docs/                # Technical documentation
```

## Documentation

- [Technical Design Doc](docs/tech-doc.md)
- [A/B Testing Guide](docs/ab-testing.md)
- [Explainability](docs/explainability.md)
- [On-Device Cache](docs/on-device-cache.md)
- [TorchServe Setup](torchserve/README.md)
- [Kubernetes Deployment](deploy/k8s/README.md)

## License

MIT

