# Inference API
FastAPI endpoints: GET /health reports whether the model file exists and whether the engine is loaded. POST /predict accepts multipart image uploads and optionally includes a local feature-distance heatmap. GET /benchmarks returns the saved report. GET /history returns stored inspection metadata.
The prediction response includes inspection_id, filename, decision (NORMAL or ANOMALY), score, threshold, latency_ms and an optional heatmap. The inference engine is instantiated lazily on the first prediction. Requests with invalid or unsupported images are rejected; the API rejects payloads larger than 12 MB and reports a missing model as HTTP 503.
The API is unauthenticated and must be used locally, not exposed publicly. Inference runs on the CPU.
