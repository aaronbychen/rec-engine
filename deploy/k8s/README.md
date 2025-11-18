# Kubernetes Deployment (Step 4)

This folder contains opinionated manifests for running the online stack (TorchServe recall, feature-join API, Redis cache) plus Prometheus scraping.

## Contents
- `namespace.yaml` – Dedicated `rec-engine` namespace.
- `artifacts-pvc.yaml` – PVCs for shared model/ranker artifacts and TorchServe model store.
- `torchserve-*.yaml` – ConfigMap, Deployment, and Service for TorchServe (2 replicas, metrics @8082).
- `feature-join-*.yaml` – FastAPI feature join Deployment + Service (2 replicas).
- `redis-statefulset.yaml` – Single-node Redis with persistent storage.
- `servicemonitor.yaml` – Prometheus Operator ServiceMonitors for TorchServe and the feature join API.
- `kustomization.yaml` – Convenience entry point to apply everything at once (`kubectl apply -k deploy/k8s`).

## Prerequisites
1. Build/push images that contain this repo (`ghcr.io/your-org/rec-engine-api:latest`) and a TorchServe model store with `recall.mar`.
2. Provision storage that backs the PVCs (`rec-engine-artifacts`, `torchserve-models`), ensuring the trained artifacts (Two-Tower weights, Faiss index, ranker metadata) are synced into those volumes.
3. Install the Prometheus Operator (for the `ServiceMonitor` CRD) or adjust `servicemonitor.yaml` to match your monitoring stack.

## Apply
```bash
kubectl apply -f deploy/k8s/namespace.yaml
kubectl apply -f deploy/k8s/artifacts-pvc.yaml
kubectl apply -k deploy/k8s
```

Monitor rollout:
```bash
kubectl -n rec-engine get pods
kubectl -n rec-engine logs deploy/torchserve
kubectl -n rec-engine logs deploy/feature-join
```

Port-forward for manual verification:
```bash
kubectl -n rec-engine port-forward svc/torchserve 8085:8085
curl -X POST http://localhost:8085/predictions/recall -d '{"user_id":"demo","top_k":20}'

kubectl -n rec-engine port-forward svc/feature-join 8000:8000
curl -X POST http://localhost:8000/features \
  -H "Content-Type: application/json" \
  -d '{"user_id":"demo","session_id":"sess-1","item_ids":["sku-1","sku-2"]}'
```

Prometheus will automatically scrape `torchserve` (port `metrics`) and the feature join API (`/metrics` on port 8000) once the operator’s `release=prometheus` selector matches your installation.

