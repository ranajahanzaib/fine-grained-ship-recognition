# API

The Rust service serves this contract at `GET /api/v1/openapi.json`; the source specification is [openapi.json](../openapi.json).

The Rust service exposes `GET /health`, `GET /api/v1/health`, `GET /api/v1/models`, `GET /api/v1/models/current`, `POST /api/v1/inference` (also available as `POST /predict`), and `POST /api/v1/inference/batch`. Configure its bind address with `API_ADDR`; the local default is `127.0.0.1:8080`.

Health reports `model_available`. `GET /api/v1/models` returns configured model metadata in default-selection order; `GET /api/v1/models/current` returns the first model for compatibility, or HTTP 503 when no model is configured. To enable inference, export a flat or hierarchical checkpoint with `uv run --group ml sar-platform export-model artifacts/models/<run-id>` and set `MODEL_CONTRACT_PATH` to that run's `model-contract.json`. Multiple contracts can be loaded with `MODEL_CONTRACT_PATHS`, a platform-separated path list. Every model in a multi-model registry must have a unique `model_id`. Startup verifies each contract version, path confinement, input/output names, taxonomy mappings, and ONNX SHA-256 before accepting requests.

Request body:

```json
{ "pixels": [0.0, 0.1, 0.2] }
```

`pixels` must contain exactly `side * side` row-major float values in `[0,1]`, representing already-preprocessed normalized intensity for the contract's single-channel input. Flat models return calibrated probabilities and the predicted dataset class ID. Hierarchical models return object status, calibrated category probabilities, and a subtype selected only from the predicted category's children. The selected subtype confidence is conditional on that category; when it is below the contract's `min_confidence`, the service returns a category-only resolution with no subtype ID or confidence. The hierarchy response reports this threshold and joint per-class subtype probabilities, formed from each parent's calibrated conditional child scores and the category probabilities. Responses include model ID and version when present in the contract. If a validation-selected flat open-set method is included in the contract, the response also includes its score, method, threshold and known/unknown status. Flat contracts support max-softmax, max-logit, entropy and energy scores. Distance methods and OpenMax remain offline evaluation methods. The endpoint does not perform TIFF decoding or preprocessing. Invalid input returns HTTP 400; runtime failures return HTTP 500.

JSON request bodies are capped at 32 MiB, enough for a maximum 1024 × 1024 normalized input encoded as decimal JSON values. The service serializes access to each ONNX session. It has no authentication or rate limiting; bind it only to a trusted local network until deployment security controls are added.

Single inference requests may include `model_id`; omitting it selects the first configured model. An unknown ID returns HTTP 404. Batch requests use an `images` array of 1–16 inference request objects, each with a `pixels` array and optional `model_id` in the same format as the single-image endpoint. The combined pixel count cannot exceed 1,048,576. The service validates every item before returning predictions in matching order. It evaluates batch items sequentially through ONNX sessions.

The web application exposes `GET /api/research/samples` with `offset`, `limit`, `q`, `ship=true`, and `split={partition}` query parameters. Split assignments come from the latest generated public split index and include its protocol in sample records. The index contains sample IDs, partition names, and artifact fingerprints only; it omits source paths, vessel-group IDs, checksums, MMSI values, and source-side identifiers. Thumbnail, TIFF display-preview, and normalized-array routes require canonical sample IDs present in the sanitized sample index. Raw TIFF bytes are not served.
