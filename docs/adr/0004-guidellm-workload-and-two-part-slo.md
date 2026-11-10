# ADR-0004: GuideLLM Trace Replay, Saturation Guard, and Two-Part Latency SLO

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Benchmarking throughput at unconstrained latency or with saturating client generators masks queuing collapse and produces incomparable numbers across engines.

## Decision

1. Use `GuideLLM 0.8.1` as the primary open-loop and trace-replay load generator over synthetic CiteRight (regulatory RAG) and Dutybound (compliance obligation extraction) trace corpora, cross-checking headline goodput points with `vllm bench serve --goodput` rather than generic HTTP load testers or legacy serving scripts.
2. Enforce a fixed two-part tail-latency SLO frozen before study sweeps: `p95 TTFT <= 1,000 ms` and `p95 TPOT <= 100 ms`.
3. Record client host CPU utilization on every sweep and reject any point where `client_cpu_pct >= 80%` (`client_saturated == true`) before computing non-interpolated goodput (output tok/s).

## Consequences

- Every configuration reports exact measured goodput at the two-part SLO, never interpolated values between load steps.
