# Gateway API + llm-d Inference Extension Layer

Pinned upstream components:

- Gateway API CRDs: `kubernetes-sigs/gateway-api` `v1.7.0`
- Gateway API Inference Extension (`InferencePool`): `kubernetes-sigs/gateway-api-inference-extension` `v1.6.2`
- `llm-d-router` Endpoint Picker & `InferenceObjective`: `llm-d/llm-d-router` `v1.0.0` (`ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.0.0`)
- Inference simulator for CI and `kind`: `ghcr.io/llm-d/llm-d-inference-sim:v1.2.0`

Routing ownership lives strictly in the Gateway + `InferencePool` + `EndpointPickerConfig` layer (`HTTPRoute` annotation `engineroom.bhaskarjha.dev/routing-owner: llm-d-gateway`), never in application code. Priority differentiation binds `regulatory-critical` (priority `100`) and `regulatory-best-effort` (priority `10`) to `engineroom-pool` via `InferenceObjective` (`llm-d.ai/v1`).
