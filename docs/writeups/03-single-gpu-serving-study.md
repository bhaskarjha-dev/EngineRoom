# Single-GPU LLM Serving Study: $/M Output Tokens at a Two-Part Tail-Latency SLO

This write-up documents the single-GPU serving, quantization parity, ablation, roofline, and unit-economics measurements recorded in [evidence.json](../../evidence.json) and under `results/` (primary serving sweeps anchored to commit `b81120f`; CUDA-event roofline, `ncu`/`nsys` profiles, SVG figures, and reconciled cost ledger updated through HEAD).

## 1. Hardware, Engines, and Experimental Controls

All local measurements were executed uncontended on a single `NVIDIA RTX 3500 Ada Generation Laptop GPU` (`12,282 MiB` VRAM, SM 8.9, 40 SMs, NVIDIA driver `596.71`, CUDA `13.0`, PyTorch `2.14.0+cu130`) inside WSL2 `Ubuntu 24.04`.

- **Serving engines:** `vLLM 0.34.0` and `SGLang 0.5.23` (digest-pinned wheel metadata recorded per run in `env.json`).
- **Base model and quantized arms:** `Qwen/Qwen3-4B` in `BF16`, `llm-compressor 0.15.0` `FP8_DYNAMIC` (`checkpoints/Qwen--Qwen3-4B-fp8`), and 128-sample calibrated `AWQ W4A16` (`checkpoints/Qwen--Qwen3-4B-awq`), alongside a `Qwen/Qwen3-0.6B` `BF16` Stage 1 smoke check (`study-smoke-vllm-qwen3-0-6b`).
- **Workloads and frozen two-part SLO:** `GuideLLM 0.8.1` replaying synthetic `citeright-rag` traces (mean `827.0` input tokens) and `dutybound-agent` traces (mean `553.3` input tokens; `550.6` input tokens in the merged-weight run) across `3` repeats per arrival rate (`1.0`, `2.0`, `4.0`, and `6.0` req/s; `1.0`, `2.0`, `4.0` req/s for `BF16` arms). Goodput is reported strictly as the median output tokens/s at the highest discrete request rate where every repeat completes with zero errors, `p95 TTFT <= 1,000 ms`, `p95 TPOT <= 100 ms`, and `client_saturated == false` (maximum observed client CPU utilization across all runs was `42.0%`, below the `80.0%` saturation gate).
- **Cross-check harness:** Top `vLLM` study configurations were cross-checked at the passing rate using `vllm bench serve --goodput` with random `512`-token input / `96`-token output requests.

## 2. Empirical Hardware Roofline Bounds

Using `make roofline` ([results/roofline/roofline.json](../../results/roofline/roofline.json) and [docs/roofline.md](../roofline.md)), empirical CUDA microbenchmarks on this `RTX 3500 Ada` GPU measured:

![GPU Roofline and Nsight Compute Profile](../figures/roofline_ada_vs_l4.svg)

| GPU | Peak BF16 GEMM (TFLOP/s) | Memory Bandwidth (GB/s) | Ridge Point (FLOP/byte) | Source |
|---|---:|---:|---:|---|
| NVIDIA RTX 3500 Ada Generation Laptop GPU (12 GB) | `58.88` (datasheet `34.6`) | `372.22` (datasheet `384.0`) | `158.19` | Measured CUDA 4096x4096 BF16 GEMM + 256 MiB D2D copy |
| NVIDIA L4 (24 GB PCIe) | `121.0` | `300.0` | `403.33` | Modeled from datasheet (pending 1-hour confirmation run) |

Measured sustained BF16 Tensor Core throughput exceeded the base laptop TGP datasheet figure under boost clocks (`58.88` vs `34.6 TFLOP/s`), while hardware-timed D2D copy bandwidth measured `372.22 GB/s` (`96.9%` of the `384.0 GB/s` GDDR6 theoretical ceiling), placing single-batch decode firmly on the memory-bandwidth slope while batched prefill approaches the compute roof.

Direct NVIDIA Nsight Compute (`ncu 2025.3.1`) profiling on `Qwen3-4B` MLP projection shapes (`hidden=2560`, `intermediate=9728`, [ncu_kernels.json](../../results/roofline/ncu_kernels.json)) and Nsight Systems (`nsys 2025.3.2`) host-dispatch profiling across `36` `Qwen3-4B` layers ([nsys_timeline.json](../../results/roofline/nsys_timeline.json)) quantify both sides of this bottleneck:

- **Kernel counters (`ncu 2025.3.1`):** `1024`-token `BF16` prefill reaches `87.87%` Tensor Core / SM throughput (`14.65%` DRAM, `1,290.00 us`), `SM 8.9` `FP8` (`e4m3`) prefill cuts kernel duration `1.98x` to `650.27 us` (`87.30%` Tensor Core, `12.88%` DRAM), `batch=1` decode hits `89.56%` DRAM throughput with `0.00%` Tensor Core utilization (`166.59 us`), and batching decode to `batch=16` raises SM utilization to `66.21%` (`79.35%` DRAM) while keeping kernel duration nearly flat (`188.35 us`, `+13.1%` time for `16x` tokens).
- **Host dispatch timeline (`nsys 2025.3.2`):** Across `20` decode steps of `36` `Qwen3-4B` transformer blocks (`q`/`k`/`v`/`o` + `gate`/`up`/`down`), replay via CUDA Graph reduced `batch=1` step latency from `20.690 ms` eager (`15,671` `cudaLaunchKernel` calls across the profile averaging `23.74 us` each) to `18.362 ms` (`1.127x` speedup, saving `2.328 ms/step` of host launch overhead), and reduced `batch=16` step latency from `19.442 ms` to `18.799 ms` (`1.034x`).

## 3. vLLM vs. SGLang Goodput and Cost at the Latency SLO

![Measured Single-GPU Goodput and Controlled Ablation Effects](../figures/goodput_and_ablations.svg)

Table 1 summarizes every measured serving run in `evidence.json`, ordered by workload and precision (`1 USD = 85.00 INR` per [configs/prices.yaml](../../configs/prices.yaml), `2026-11-28`, using `$0.22/hr` amortized workstation cost for local `$/M` comparisons while actual cloud spend remains `0.00 INR`).

| Evidence Row ID | Engine / Arm | Workload | Max SLO Rate (rps) | Goodput (tok/s) | Worst p95 TTFT (ms) | Worst p95 TPOT (ms) | $/M Out (INR/M) | Results Artifact |
|---|---|---|---:|---:|---:|---:|---:|---|
| `study-smoke-vllm-qwen3-0-6b` | `vLLM 0.34.0` (`Qwen3-0.6B` BF16) | `smoke` | `4.0` | `254.37` | `102.26` | `9.85` | `$0.2402` (`20.42`) | [study_summary.json](../../results/study/smoke_vllm_qwen3_0.6b/2026-11-28-b81120f/study_summary.json) |
| `study-study-vllm-qwen3-4b-bf16-citeright` | `vLLM 0.34.0` (`Qwen3-4B` BF16) | `citeright-rag` | `2.0` | `234.28` | `181.97` | `28.65` | `$0.2608` (`22.17`) | [study_summary.json](../../results/study/study_vllm_qwen3_4b_bf16_citeright/2026-11-28-b81120f/study_summary.json) |
| `study-study-vllm-qwen3-4b-fp8-citeright` | `vLLM 0.34.0` (`Qwen3-4B` FP8) | `citeright-rag` | `6.0` | `536.45` | `256.48` | `20.95` | `$0.1139` (`9.68`) | [study_summary.json](../../results/study/study_vllm_qwen3_4b_fp8_citeright/2026-11-28-b81120f/study_summary.json) |
| `study-study-vllm-qwen3-4b-awq-citeright` | `vLLM 0.34.0` (`Qwen3-4B` AWQ W4A16) | `citeright-rag` | `6.0` | `651.75` | `227.44` | `14.37` | `$0.0938` (`7.97`) | [study_summary.json](../../results/study/study_vllm_qwen3_4b_awq_citeright/2026-11-28-b81120f/study_summary.json) |
| `study-study-sglang-qwen3-4b-fp8-citeright` | `SGLang 0.5.23` (`Qwen3-4B` FP8) | `citeright-rag` | `6.0` | `466.92` | `139.62` | `34.55` | `$0.1309` (`11.13`) | [study_summary.json](../../results/study/study_sglang_qwen3_4b_fp8_citeright/2026-11-28-b81120f/study_summary.json) |
| `study-study-vllm-qwen3-4b-fp8-dutybound` | `vLLM 0.34.0` (`Qwen3-4B` FP8, schema) | `dutybound-agent` | `6.0` | `505.33` | `277.73` | `19.80` | `$0.1209` (`10.28`) | [study_summary.json](../../results/study/study_vllm_qwen3_4b_fp8_dutybound/2026-11-28-b81120f/study_summary.json) |
| `study-study-sglang-qwen3-4b-fp8-dutybound` | `SGLang 0.5.23` (`Qwen3-4B` FP8, schema) | `dutybound-agent` | `6.0` | `402.72` | `137.62` | `37.73` | `$0.1517` (`12.89`) | [study_summary.json](../../results/study/study_sglang_qwen3_4b_fp8_dutybound/2026-11-28-b81120f/study_summary.json) |
| `study-merged-weights-bf16` | `vLLM 0.34.0` (`Qwen3-4B` merged BF16, schema) | `dutybound-agent` | `4.0` | `309.78` | `192.34` | `24.84` | `$0.1973` (`16.77`) | [study_summary.json](../../results/study/merged_weights_bf16/2026-11-28-b81120f/study_summary.json) |

### Key Serving Findings

1. **KV-cache headroom and weight-bandwidth scaling govern 12 GB goodput:** In `BF16` (`study-study-vllm-qwen3-4b-bf16-citeright`), `~8.0 GB` of model weights leaves tight KV capacity (`max_model_len=1664`, `gpu_memory_utilization=0.82`), reaching `78.3%` of empirical D2D bandwidth (`291.4 GB/s`) at `2.0 rps` (`234.28 tok/s`) and breaching the `1,000 ms` TTFT SLO at `4.0 rps` (`2,440.99 ms` worst p95 TTFT). Compressing weights to `FP8` (`~4.2 GB`) and `AWQ W4A16` (`~2.4 GB`) doubles or triples available KV cache and lowers weight bytes per decode step: on `citeright-rag`, `FP8` reaches `536.45 tok/s` (`2.29x` BF16) and `AWQ W4A16` reaches `651.75 tok/s` (`2.78x` BF16, `14.37 ms` worst p95 TPOT, `$0.0938/M` output tokens).
2. **`vLLM` vs. `SGLang 0.5.23` (`FP8`) shows a TTFT-versus-decode tradeoff:** On both `citeright-rag` and `dutybound-agent` at `6.0 rps`, `SGLang 0.5.23` delivered lower worst-case `p95 TTFT` (`139.62 ms` vs. `256.48 ms` on CiteRight; `137.62 ms` vs. `277.73 ms` on Dutybound, driving `47.39 TFLOP/s` or `80.5%` empirical prefill peak on CiteRight), whereas `vLLM 0.34.0` sustained lower `p95 TPOT` (`20.95 ms` vs. `34.55 ms` on CiteRight; `19.80 ms` vs. `37.73 ms` on Dutybound) and higher goodput (`+14.9%` on CiteRight, `+25.5%` on Dutybound).
3. **Cold JIT sensitivity in `SGLang` and `vllm bench serve` cross-check:** During repeat 1 at `1.0 rps` on `study-study-sglang-qwen3-4b-fp8-citeright`, `SGLang`'s FlashInfer JIT compiler triggered a one-time kernel build stall (`55,516.37 ms` p95 TTFT, `435.80 ms` p95 TPOT; WSL2 also required `ninja-build`), after which repeats 2 and 3 dropped to `77.03 ms` and `70.17 ms` p95 TTFT (`15.28 ms` and `15.25 ms` TPOT) and rates `2.0`, `4.0`, and `6.0 rps` passed across all 3 repeats. On `vLLM`, independent `vllm bench serve --goodput` cross-checks with unshared random `512`-token prompts confirmed the ranking (`412.55 tok/s` AWQ, `360.79 tok/s` FP8 CiteRight, `357.42 tok/s` FP8 Dutybound, `148.80 tok/s` BF16 CiteRight), while running lower in absolute tok/s than `GuideLLM` because random prompts cannot reuse prefix-cache blocks.

## 4. Controlled Ablations (`n = 3` Repeats Each)

Each ablation varies a single mechanism against its matched control configuration in `evidence.json`:

| Evidence Row ID | Treatment vs. Control | Goodput Delta (tok/s) | p95 TTFT Delta (ms) | p95 TPOT Delta (ms) | Results Artifact |
|---|---|---:|---:|---:|---|
| `ablation-ablation-prefix-caching-off` | Prefix caching off vs. `study-study-vllm-qwen3-4b-fp8-citeright` | `-54.54` (`481.91` vs. `536.45`) | `+205.04` (`461.52` vs. `256.48`) | `+13.97` (`34.92` vs. `20.95`) | [ablation_summary.json](../../results/ablations/ablation_prefix_caching_off/2026-11-28-b81120f/ablation_summary.json) |
| `ablation-ablation-schema-decoding-unconstrained` | Unconstrained vs. `study-study-vllm-qwen3-4b-fp8-dutybound` | `+2.00` (`507.33` vs. `505.33`) | `-12.64` (`265.09` vs. `277.73`) | `-1.10` (`18.70` vs. `19.80`) | [ablation_summary.json](../../results/ablations/ablation_schema_decoding_unconstrained/2026-11-28-b81120f/ablation_summary.json) |
| `ablation-ablation-adapter-vs-merged` | Runtime PEFT LoRA (`r=16`) vs. `study-merged-weights-bf16` | `-13.94` (`295.84` vs. `309.78`) | `+86.55` (`278.89` vs. `192.34`) | `+6.36` (`31.20` vs. `24.84`) | [ablation_summary.json](../../results/ablations/ablation_adapter_vs_merged/2026-11-28-b81120f/ablation_summary.json) |
| `ablation-ablation-speculative-decoding` | N-gram speculative (`k=3`) vs. `study-study-vllm-qwen3-4b-fp8-citeright` | `-9.80` (`526.65` vs. `536.45`) | `-3.63` (`252.85` vs. `256.48`) | `+3.76` (`24.71` vs. `20.95`) | [ablation_summary.json](../../results/ablations/ablation_speculative_decoding/2026-11-28-b81120f/ablation_summary.json) |

- **Prefix caching (`-54.54 tok/s` when disabled):** On `citeright-rag`, Prometheus metrics show `261,248` prefix cache hits out of `286,579` queries (`91.2%` hit rate) when prefix caching is active. Disabling it drops hits to `0`, raises worst p95 TTFT by `+80%`, and reduces goodput by `10.2%`.
- **Schema-constrained decoding (`+2.00 tok/s` unconstrained):** Enforcing the 6-field strict regulatory JSON schema adds only `~0.4%` throughput cost (`505.33` vs. `507.33 tok/s`) and `+1.10 ms` p95 TPOT on `dutybound-agent`.
- **Dynamic LoRA adapter vs. merged BF16 (`-13.94 tok/s`):** Serving `regulatory-extract-v1` (`rank=16`) via `--enable-lora` reduces goodput by `4.5%` relative to merged BF16 weights while adding `+86.55 ms` p95 TTFT and `+6.36 ms` p95 TPOT, trading modest per-step dispatch overhead for multi-tenant hot-swapping.
- **N-gram speculative decoding crossover (`-9.80 tok/s` at peak rate):** With `prompt_lookup_max=4` and `num_speculative_tokens=3`, speculative decoding improved low-concurrency decode on `citeright-rag` (`14.73 ms` vs. `16.36 ms` p95 TPOT and `143.13` vs. `140.42 tok/s` at `1.0 rps`; `266.03` vs. `259.72 tok/s` at `2.0 rps`), crossed over near `4.0 rps` (`20.03 ms` vs. `18.57 ms` p95 TPOT), and degraded at `6.0 rps` (`24.71 ms` vs. `20.95 ms` p95 TPOT, `-9.80 tok/s`) as target-model verification overhead accumulated under higher batching.

## 5. Quantized Extraction Task Parity (`n = 350` Test Cases)

Quantized checkpoints were evaluated live on `vLLM` at greedy `temperature=0.0` with `enable_thinking=False` and strict JSON-schema decoding across all `350` held-out `test` cases in `eval/cases/extraction_500.jsonl` ([results/parity/2026-11-28-b81120f/parity_summary.json](../../results/parity/2026-11-28-b81120f/parity_summary.json)), using `10,000`-resample paired percentile bootstrap intervals against the `BF16` reference (`100.00 / 100` mean score):

| Evidence Row ID | Arm | Mean Score | Delta vs. BF16 [95% Paired CI] | Gate (`CI Low > -2.0`) |
|---|---|---:|---|---|
| `parity-bf16-aa` | `Qwen/Qwen3-4B-BF16-AA` | `100.00` | `+0.00 pts [+0.00, +0.00]` | `pass` |
| `parity-fp8` | `Qwen/Qwen3-4B-FP8` | `100.00` | `+0.00 pts [+0.00, +0.00]` | `pass` |
| `parity-awq-4bit` | `Qwen/Qwen3-4B-AWQ-W4A16` | `100.00` | `+0.00 pts [+0.00, +0.00]` | `pass` |

Both `FP8_DYNAMIC` and calibrated `AWQ W4A16` preserved exact strict-schema regulatory extraction parity (`0.00` points loss across all `350` test items) on this task suite.

## 6. Hosted API Break-Even and Spend Ledger (`cost-breakeven`)

![Self-Hosted Unit Economics and Monthly Hosted API Break-Even](../figures/breakeven_curve.svg)

Using `configs/prices.yaml` (`2026-11-28`) and a `4:1` input-to-output token ratio derived from the trace corpus, the reference hosted open-model API (`qwen3-4b-hosted` at `$0.10/M` input and `$0.30/M` output) yields a blended cost of `$0.7000/M` output tokens ([results/cost/cost_report.json](../../results/cost/cost_report.json)):

- **Lowest measured self-hosted unit cost:** `vLLM` `AWQ W4A16` at `$0.0938/M` output tokens (`7.97 INR/M`), versus `$0.1139/M` (`9.68 INR/M`) for `vLLM` `FP8` and `$0.2608/M` (`22.17 INR/M`) for `vLLM` `BF16` on `citeright-rag`.
- **Monthly volume break-even:** At `$0.22/hr` amortized workstation baseline (`$160.60/month` for `730 hours`), dedicated self-hosting crosses below `$0.7000/M` hosted API spend at **`229.43 M` output tokens/month** (`$160.60` vs. `$175.00/month` hosted at `250 M` output tok/mo; `$160.60` vs. `$700.00/month` at `1,000 M` output tok/mo).
- **Logged GPU-hours and cloud spend:** [docs/ops/session-log.md](../ops/session-log.md) records `1.103` local `RTX 3500 Ada 12 GB` GPU-hours (`0.727` study hours plus `0.376` ablation hours) at `0.00 INR` cloud spend, while external cloud runs (the budgeted 1-hour `24 GB L4` confirmation and GCP trial GKE run) remain deferred and unbilled.

## 7. Explicit Non-Claims

- All measured numbers apply strictly to `NVIDIA RTX 3500 Ada Generation Laptop GPU` (`12 GB`), `Qwen/Qwen3-4B` / `Qwen/Qwen3-0.6B`, pinned `vLLM 0.34.0` / `SGLang 0.5.23`, and the synthetic CiteRight/Dutybound trace and extraction suites; they are not a universal hardware or model ranking.
- `NVIDIA L4 24 GB` figures in `docs/roofline.md` and `cost_report.json` (`$474.50/month` at `$0.65/hr`) are modeled strictly from datasheet and price-table parameters (1-hour external confirmation run currently deferred).
- Structured JSON-schema extraction parity does not establish parity on open-ended creative or unconstrained reasoning tasks.
