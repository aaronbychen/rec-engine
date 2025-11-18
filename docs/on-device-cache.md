# On-Device Cache / Prefetch

## Objective
Ship a compact bundle of recall candidates + embeddings to mobile clients so that cold-start and offline experiences stay personalized while keeping bandwidth low.

## Tooling
- `src/cache/mobile_cache.py` – builds a JSON payload containing:
  - Quantized item embeddings (uint8 per dimension) plus the normalization stats required to de-quantize on device.
  - Neighbor lists per item (sourced from the Faiss ANN index) to power quick similarity lookups offline.
  - Generation timestamp + metadata (embedding dimension, etc.).

## Running the Packager
```bash
python -m src.cache.mobile_cache \
  --metadata artifacts/two_tower/metadata.json \
  --state-dict artifacts/two_tower/two_tower.pt \
  --faiss-index artifacts/faiss/items.index \
  --output artifacts/cache/mobile_cache.json \
  --top-items 1000 \
  --neighbors 10
```
- `top-items`: cap cache size (e.g., first 1k catalog items; replace with "top sellers" list when available).
- `neighbors`: number of related SKUs precomputed per entry.

## Consuming on Device
1. Ship the JSON blob via OTA config, CDN, or bundle it with app releases.
2. Clients de-quantize by reconstructing `embedding = min + (embedding_bytes / 255) * scale`.
3. Use the embeddings for quick dot products against lightweight user vectors computed locally, falling back to the precomputed neighbor list when offline.

## Future Enhancements
- Swap JSON for CBOR/protobuf to shrink payload further.
- Encrypt/sign the bundle to prevent tampering.
- Produce segment-specific caches (e.g., per locale) by running the packager multiple times with filtered item sets.
- Stream differential updates (only changed items) to keep downloads tiny.

