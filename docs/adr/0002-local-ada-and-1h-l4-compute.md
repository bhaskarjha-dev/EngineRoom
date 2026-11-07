# ADR-0002: Local RTX 3500 Ada Primary Compute and Single 1-Hour L4 Confirmation

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Running exhaustive multi-engine, multi-repeat hyperparameter sweeps on rented cloud GPUs adds unnecessary cost and weakens reproducibility checks, whereas laptop GPUs alone have 12 GB VRAM ceilings that limit high-concurrency BF16 KV cache headroom.

## Decision

1. Execute all primary vLLM vs SGLang trace sweeps, controlled ablations, quantization parity runs, and empirical roofline profiling locally on the `NVIDIA RTX 3500 Ada Generation Laptop GPU (12 GB, SM 8.9)` inside WSL2 Ubuntu (CUDA 13.2).
2. Restrict paid single-GPU cloud confirmation to a single budgeted 1-hour `NVIDIA L4 24 GB` run (same Ada Lovelace SM 8.9 generation, capped at 200 INR) specifically to confirm BF16 concurrency headroom and cross-validate the local Ada trends.
3. Do not rely on managed serverless GPU sandboxes or unbudgeted remote profiler VMs.

## Consequences

- All GPU hours and INR costs are logged transparently in `docs/ops/session-log.md`.
- Local results and pending 24 GB L4 confirmation slots remain explicitly separated in `evidence.json`.
