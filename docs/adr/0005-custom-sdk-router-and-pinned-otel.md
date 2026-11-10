# ADR-0005: Custom SDK Router and Pinned OpenTelemetry GenAI Module

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Cross-service model calls and evaluation telemetry require stable OpenAI-compatible routing and W3C-propagated tracing without introducing unpinned proxy dependencies or external SaaS trace dependencies.

## Decision

1. Route model aliases (`chat-default`, `chat-cheap`, `exp-adapter-canary`, `judge`) through `src/engineroom/llm.py` built directly over official `openai`, `google-genai`, and `anthropic` SDKs using `contracts/c5-router-config.yaml` and `configs/prices.yaml` without third-party proxy wrapper libraries.
2. Centralize OpenTelemetry GenAI semantic conventions (`opentelemetry-util-genai`, `gen_ai.provider.name`, `app.cost_usd`, `app.cost_inr`, `app.tenant`, `app.run_id`, W3C `traceparent` + `app.eval.case_id` baggage) inside `src/engineroom/telemetry.py` with prompt/response text omitted by default and without external SaaS tracing backends.

## Consequences

- Self-hosted endpoints swap into client callers via configuration alone, and trace attributes remain decoupled from upstream semconv churn.
