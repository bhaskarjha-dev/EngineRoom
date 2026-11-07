# ADR-0001: Base Model Selection for 12 GB Ada Study and Multi-LoRA Platform

- **Status:** Accepted (Stage 1)
- **Date:** 2026-11-28

## Context

EngineRoom benchmarks vLLM and SGLang across BF16, FP8, and strict 4-bit AWQ (W4A16) on a local NVIDIA RTX 3500 Ada Generation Laptop GPU (12 GB VRAM, SM 8.9), followed by a 24 GB NVIDIA L4 confirmation run and multi-LoRA Kubernetes serving. The base model must be Apache-2.0 or similarly permissive, ungated on Hugging Face for reproducible CI/local setup, small enough to serve comfortably across quantized arms with healthy KV cache headroom on 12 GB, and large enough to show realistic quantization parity behavior and multi-LoRA overhead.

## Decision

1. **Smoke and speculative-draft candidate:** `Qwen/Qwen3-0.6B` (ungated, Apache-2.0, ~1.2 GB BF16) is used for fast Stage 1 engine/harness validation and speculative decoding experiments.
2. **Primary study and multi-LoRA platform model:** `Qwen/Qwen3-4B` (ungated, Apache-2.0, ~8.0 GB BF16, ~4.3 GB FP8, ~2.5 GB AWQ W4A16) is the primary shared base model across single-GPU sweeps, `llm-compressor` quantization, extraction parity evaluation, and PEFT multi-LoRA serving.
3. **Controls and exclusions:** `microsoft/Phi-4-mini-instruct` (MIT) and `ibm-granite/granite-4.0-micro` (Apache-2.0) serve as Stage 1 memory-footprint reference checks. `google/gemma-3-1b-it` is not used as the unauthenticated default because Hugging Face marks it as manually gated under the Gemma license.

## Consequences

- On 12 GB Ada, `Qwen/Qwen3-4B` leaves ~7.7 GB for KV cache and LoRA adapters in FP8 and ~9.5 GB in AWQ W4A16, while BF16 runs validate tight-KV behavior locally and full-KV headroom on 24 GB L4.
- Revisit trigger: If `vLLM` or `SGLang` exhibits kernel incompatibilities on a specific checkpoint architecture, switch the affected engine arm to `Qwen/Qwen3-4B-Instruct-2507` or `ibm-granite/granite-4.0-micro` and record the update in `docs/adr/`.
