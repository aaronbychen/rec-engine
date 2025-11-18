# TorchServe Deployment

This folder contains everything needed to package and deploy the Two-Tower recall model with TorchServe.

## Artifacts
- `handlers/rec_handler.py` – Custom handler that loads the PyTorch weights, metadata, and Faiss index to return ANN candidates for a `user_id`.
- `config.properties` – TorchServe server configuration (ports, model store, metrics endpoint).
- `models.yaml` – Auto-load configuration for the `recall` model archive.

## Packaging
After training (`python -m src.models.train_two_tower`), create a model archive:

```powershell
torch-model-archiver `
  --model-name recall `
  --version 1.0 `
  --serialized-file artifacts/two_tower/two_tower.pt `
  --extra-files artifacts/two_tower/metadata.json,artifacts/faiss/items.index `
  --handler torchserve/handlers/rec_handler.py `
  --export-path model_store
```

Copy/volume-mount the resulting `recall.mar` into `/models` when running TorchServe (see `deploy/k8s` manifests). Update `models.yaml` if you add more archives (e.g., XGBoost ranker runners).

## Local Run
```powershell
torchserve --start --model-store model_store `
  --models recall=recall.mar `
  --ts-config torchserve/config.properties

curl -X POST "http://localhost:8085/predictions/recall" `
  -H "Content-Type: application/json" `
  -d "{\"user_id\": \"user-123\", \"top_k\": 50}"
```

For observability, scrape `http://localhost:8082/metrics` (enabled in `config.properties`).

