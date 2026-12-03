# Deployment

The Compose stack starts the Next.js research UI, Rust CPU inference API and MLflow tracking server:

```sh
docker compose config --quiet
docker compose build
docker compose up -d
```

The web UI, API and MLflow ports bind to host loopback (`3000`, `8080`, `5000`). The app containers run as non-root users. Data is mounted read-only in the web container; model artifacts are read-only in the web and API containers. MLflow uses a named persistent volume. Change these network and mount settings deliberately for a controlled deployment; the API has no authentication yet.

To enable inference, export a flat or hierarchical model and pass its container-visible contract path:

```sh
MODEL_CONTRACT_PATH=/app/artifacts/models/<run-id>/model-contract.json \
  docker compose up -d --build api
```

For a comparison workspace, set `MODEL_CONTRACT_PATHS` to a colon-separated list of contract paths visible in the API container. Each contract needs a unique `model_id`; the first listed model remains the default.

The contract path must resolve within `/app/artifacts/models` and its ONNX file must be beside it. When unset, health reports `model_available: false` and prediction responds unavailable. Data acquisition and model training remain offline workflows and should not run in the web image.

Local validation uses `docker compose config --quiet` and image builds. External image registry access is required for first builds. GPU training is not included in this deployment stack; the inference service defaults to CPU. The API caps JSON bodies at 32 MiB and serializes inference on each ONNX session. It does not include authentication or rate limiting. Public deployment requires authentication and abuse controls, TLS termination, and a separate review of dataset and artifact redistribution rights.
