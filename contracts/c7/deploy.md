# EngineRoom Deployment Unit Contract (C7)

Every container built in this repository adheres to the C7 deployment unit contract:

1. **Non-root multi-stage OCI build:** Runs as non-root UID/GID (`65532:65532` distroless for Go controller; non-root UID `10001` for Python benchmark/registry utilities). Third-party engine containers (`vLLM`, `SGLang`, `llm-d-inference-sim`) enforce non-root via Pod `securityContext` (`runAsNonRoot: true`, `allowPrivilegeEscalation: false`).
2. **Listening port:** Services bind to `$PORT` (default `8080` for controller health/metrics, `8000` for serving endpoints, `5000` for MLflow registry).
3. **Health endpoints:**
   - Liveness: `GET /healthz`
   - Readiness: `GET /readyz`
   - Serving engines map `/health` and `/v1/models` cleanly in Kubernetes probes.
4. **Configuration & secrets:** All runtime settings come from environment variables (`REGISTRY_URI`, `HOLDOUT_GATE_URL`, `PROMETHEUS_URL`, `OTEL_EXPORTER_OTLP_ENDPOINT`, `ENGINEROOM_ROUTER_CONFIG`). Credentials live only in Kubernetes `Secret` / Secret Manager references, never baked into images.
5. **Observability & shutdown:** Structured JSON logs on `stdout` carrying `trace_id` where applicable; graceful shutdown on `SIGTERM` releasing controller leader leases and flushing OpenTelemetry span processors.
