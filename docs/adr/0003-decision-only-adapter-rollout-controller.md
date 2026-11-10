# ADR-0003: Decision-Only Go AdapterRollout Controller

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Hot-loaded LoRA adapters mutate state inside running inference pods rather than changing Deployment pod templates, making standard pod rollout controllers (such as Argo Rollouts or Flagger) awkward fits. Conversely, embedding HTTP reverse-proxy or request-routing logic inside a Kubernetes controller duplicates the Gateway API data plane.

## Decision

1. Delegate all request routing, KV-cache/queue-aware endpoint picking, traffic splitting, and priority shedding to `Gateway API Inference Extension` (`InferencePool v1`, `InferenceObjective`) and `llm-d 1.0`.
2. Build `AdapterRollout` (`engineroom.bhaskarjha.dev/v1alpha1`) in Go 1.27 using `controller-runtime v0.25.x` strictly as a **decision-only control-plane reconciler**:
   - Verifies immutable adapter digests in the MLflow 3.18 registry.
   - Evaluates extraction parity gate outcomes and Sloth multi-window error-budget burn rates after `minRequests` and `minStepDuration`.
   - Advances phases (`Validating`, `Canary`, `Promoted`, `RolledBack`, `Failed`) and updates CR status, target state `ConfigMap`, and gateway weight annotations.
3. Verify every transition and failure mode (gate failure, burn-rate spike, insufficient traffic, telemetry outage, restart idempotency, deletion finalizer) in CI using `controller-runtime` `envtest`.

## Consequences

- Clean boundary between control logic (Go) and request proxy/scheduling (`llm-d` + Envoy).
- Controller contains zero proxy listeners or packet forwarding code.
