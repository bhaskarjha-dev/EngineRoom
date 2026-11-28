# EngineRoom

Self-hosted LLM serving: a single-GPU study of cost at a two-part tail-latency SLO (`vLLM` vs `SGLang`, `GuideLLM` trace replay, `FP8`/`AWQ` quantization parity), paired with a Kubernetes multi-LoRA serving platform (`InferencePool v1` + `llm-d 1.0`, `KEDA`, `Sloth`) and a decision-only Go `AdapterRollout` controller.

## Evidence Summary

<!-- BEGIN_EVIDENCE -->
| ID | Claim | Metric | Value | n | Method | Level | Command | Hardware / Model | Results |
|---|---|---|---|---:|---|---|---|---|---|
| `parity-bf16-aa-fixture` | Quantized extraction parity (bf16_aa_fixture vs BF16 reference) | Extraction delta (points) [95% paired CI] | +0.00 pts [+0.00, +0.00] (pass) | 350 | 10,000-resample paired bootstrap on strict schema extraction | `v0` | `make eval` | offline-schema-fixture / Ada 12 GB | [results/parity/2026-11-28-uncommitted-offline/parity_summary.json](results/parity/2026-11-28-uncommitted-offline/parity_summary.json) |
| `cost-breakeven` | Self-hosted $/M tokens at p95 SLO and hosted API break-even curve | $/M output tokens & monthly break-even volume | Local spend 0.00 INR | 0 | Derived from prices.yaml (2026-11-28) | `v0` | `make cost` | RTX 3500 Ada 12 GB | [results/cost/cost_report.json](results/cost/cost_report.json) |
| `platform-priority-step` | Priority queueing & best-effort shedding preserves priority p95 latency | Priority p95 latency, shed share & recovery | priority_p95=91.0 ms; best_effort_shed=80.6%; median_recovery=0.12 s | 3 | 3-repeat load-step drill (simulator) | `v0` | `make step-test` | llm-d priority simulator (simulator) | [results/platform/step/2026-11-28-uncommitted/step_results.json](results/platform/step/2026-11-28-uncommitted/step_results.json) |
| `go-controller-envtest` | Decision-only Go AdapterRollout controller passes envtest suite | Passing envtest integration subtests | 7/7 scenarios passed | 7 | controller-runtime envtest (real etcd + kube-apiserver) | `V1` | `make test` | Go 1.27 + envtest 1.37.0 | [results/platform/envtest_summary.json](results/platform/envtest_summary.json) |
| `chaos-bad-adapter` | Staged failover drill (bad-adapter) recovers within 5 min | Median and max recovery time (s) | median=0.22 s; max=0.23 s (<300 s) | 3 | 3-repeat staged fault drill (staged_simulator) | `v0` | `make chaos SCENARIO=bad-adapter` | Staged simulator fault drill | [results/chaos/bad-adapter/2026-11-28-uncommitted/chaos_results.json](results/chaos/bad-adapter/2026-11-28-uncommitted/chaos_results.json) |
| `chaos-node-loss` | Staged failover drill (node-loss) recovers within 5 min | Median and max recovery time (s) | median=0.22 s; max=0.23 s (<300 s) | 3 | 3-repeat staged fault drill (staged_simulator) | `v0` | `make chaos SCENARIO=node-loss` | Staged simulator fault drill | [results/chaos/node-loss/2026-11-28-uncommitted/chaos_results.json](results/chaos/node-loss/2026-11-28-uncommitted/chaos_results.json) |
| `chaos-oom` | Staged failover drill (oom) recovers within 5 min | Median and max recovery time (s) | median=0.22 s; max=0.25 s (<300 s) | 3 | 3-repeat staged fault drill (staged_simulator) | `v0` | `make chaos SCENARIO=oom` | Staged simulator fault drill | [results/chaos/oom/2026-11-28-uncommitted/chaos_results.json](results/chaos/oom/2026-11-28-uncommitted/chaos_results.json) |
| `nightly-holdout-drift` | Nightly Holdout trace-sample drift check | Mean sampled extraction score | 100.00/100 (pass) | 40 | Scheduled sampled-trace scorer | `v0` | `make drift` | Holdout gate verifier | [results/drift/2026-11-28-uncommitted/drift_report.json](results/drift/2026-11-28-uncommitted/drift_report.json) |
<!-- END_EVIDENCE -->

## Explicit Non-Claims

- Benchmark measurements hold strictly for the named local GPU (`NVIDIA RTX 3500 Ada Generation Laptop GPU 12 GB`), pinned engine versions and digests, synthetic CiteRight and Dutybound trace workloads, and the named open model (`Qwen/Qwen3-4B` / `Qwen/Qwen3-0.6B`). They are not a universal ranking across hardware generations.
- Multi-GPU tensor or pipeline parallelism and H100/Blackwell clusters are unmeasured. Any cross-hardware projection is explicitly tagged as modeled from datasheet parameters rather than measured.
- Task parity measures structured regulatory JSON extraction under strict schema decoding rather than open-ended chat quality.
- Kubernetes platform drills executed locally use `kind` or simulated HTTP/ASGI endpoints and staged chaos faults rather than 30-day unattended multi-region production traffic.
- `AdapterRollout` strictly decides adapter promotion and rollback state; traffic splitting, KV-cache/queue-aware routing, and priority load shedding remain inside `InferencePool` and `llm-d 1.0`.
- Public list-price break-even lines derive from committed `configs/prices.yaml` tables rather than private committed-use enterprise discounts.
- Pending human-executed cloud runs (such as the budgeted 1-hour `24 GB L4` confirmation and personal GCP trial GKE deployment) remain marked `pending_human` until executed and logged.

## Quick Start

```bash
make setup
make check
make test
make demo
```

For dedicated single-GPU runs (`>= 12 GB` CUDA GPU, Linux / WSL2):

```bash
bash scripts/setup_engines.sh
make gpu-status
make gpu-study
```

See [docs/architecture.md](docs/architecture.md) for system architecture, [docs/roofline.md](docs/roofline.md) for GPU roofline notes, and [docs/PROCESS.md](docs/PROCESS.md) for build and verification methodology.
