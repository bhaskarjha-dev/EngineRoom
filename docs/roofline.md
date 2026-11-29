# GPU Roofline Analysis (RTX 3500 Ada 12 GB & NVIDIA L4 24 GB)

![GPU Roofline and Nsight Compute Profile](figures/roofline_ada_vs_l4.svg)

## Hardware Bounds

| GPU | Peak FP16/BF16 (TFLOP/s) | Memory Bandwidth (GB/s) | Ridge Point (FLOP/byte) | Source |
|---|---:|---:|---:|---|
| NVIDIA RTX 3500 Ada Generation Laptop GPU (12 GB) | 58.88 (datasheet 34.6) | 372.22 (datasheet 384.0) | 158.19 | Empirical CUDA BF16 GEMM + D2D bandwidth microbenchmark on RTX 3500 Ada (SM 8.9) |
| NVIDIA L4 (24 GB PCIe) | 121.0 | 300.0 | 403.33 | Modeled from NVIDIA L4 datasheet (pending 1h confirmation run) |

## Measured Serving Operating Points

| Config | Engine | Model | Quant | Goodput (tok/s) | Prefill TFLOP/s | Decode GB/s |
|---|---|---|---|---:|---:|---:|
| merged_weights_bf16 | vllm | Qwen/Qwen3-4B | bf16 | 309.8 | 22.90 (38.9%) | 340.1 (91.4%) |
| smoke_vllm_qwen3_0.6b | vllm | Qwen/Qwen3-0.6B | bf16 | 254.4 | 6.41 (10.9%) | 132.9 (35.7%) |
| study_sglang_qwen3_4b_fp8_citeright | sglang | Qwen/Qwen3-4B | fp8 | 466.9 | 47.39 (80.5%) | 123.3 (33.1%) |
| study_sglang_qwen3_4b_fp8_dutybound | sglang | Qwen/Qwen3-4B | fp8 | 402.7 | 32.16 (54.6%) | 112.2 (30.2%) |
| study_vllm_qwen3_4b_awq_citeright | vllm | Qwen/Qwen3-4B | awq | 651.8 | 29.09 (49.4%) | 181.4 (48.7%) |
| study_vllm_qwen3_4b_bf16_citeright | vllm | Qwen/Qwen3-4B | bf16 | 234.3 | 36.36 (61.8%) | 291.4 (78.3%) |
| study_vllm_qwen3_4b_fp8_citeright | vllm | Qwen/Qwen3-4B | fp8 | 536.5 | 25.80 (43.8%) | 204.3 (54.9%) |
| study_vllm_qwen3_4b_fp8_dutybound | vllm | Qwen/Qwen3-4B | fp8 | 505.3 | 15.94 (27.1%) | 247.9 (66.6%) |

## Nsight Compute Kernel Profile (NVIDIA Nsight Compute 2025.3.1 (ncu))

| Phase / Shape | Kernel | Duration (us) | SM % Peak | Tensor Pipe % | DRAM % Peak |
|---|---|---:|---:|---:|---:|
| Prefill BF16 (1024x2560x9728) | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nn` | 1290.00 | 87.87% | 87.87% | 14.65% |
| Prefill FP8 E4M3 SM8.9 (1024x2560x9728) | `sm89_xmma_gemm_e4m3bf16_e4m3f32_f32_tn_n_tilesize128x64x64_stage4_warpsize2x2x1_tensor16x8x32_algo2_execute_kernel__5x_cublas` | 650.27 | 87.30% | 87.30% | 12.88% |
| Decode Batch=1 BF16 GEMV (1x2560x9728) | `cublasGemv_bf16_internal` | 166.59 | 42.64% | 0.00% | 89.56% |
| Decode Batch=16 BF16 GEMM (16x2560x9728) | `cutlass::Kernel2_bf16_gemm` | 188.35 | 66.21% | 18.77% | 79.35% |

## Nsight Systems Timeline Profile (NVIDIA Nsight Systems version 2025.3.2.474-253236389321v0)

| Decode Regime (36 Layers, Qwen3-4B Shapes) | Steps | Total Time (ms) | Step Time (ms) | Speedup vs Eager | Saved Host Overhead (ms/step) |
|---|---:|---:|---:|---:|---:|
| `decode_b1_eager_36layers` | 20 | 413.800 | 20.690 | - | - |
| `decode_b16_eager_36layers` | 20 | 388.834 | 19.442 | - | - |
| `decode_b16_cudagraph_36layers` | 20 | 375.974 | 18.799 | 1.034x | 0.643 |
| `decode_b1_cudagraph_36layers` | 20 | 367.237 | 18.362 | 1.127x | 2.328 |
