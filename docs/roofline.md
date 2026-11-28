# GPU Roofline Analysis (RTX 3500 Ada 12 GB & NVIDIA L4 24 GB)

## Hardware Bounds

| GPU | Peak FP16/BF16 (TFLOP/s) | Memory Bandwidth (GB/s) | Ridge Point (FLOP/byte) | Source |
|---|---:|---:|---:|---|
| NVIDIA RTX 3500 Ada Generation Laptop GPU (12 GB) | 56.22 (datasheet 34.6) | 282.88 (datasheet 384.0) | 198.74 | Empirical CUDA BF16 GEMM + D2D bandwidth microbenchmark on RTX 3500 Ada (SM 8.9) |
| NVIDIA L4 (24 GB PCIe) | 121.0 | 300.0 | 403.33 | Modeled from NVIDIA L4 datasheet (pending 1h confirmation run) |

## Measured Serving Operating Points

| Config | Engine | Model | Quant | Goodput (tok/s) | Prefill TFLOP/s | Decode GB/s |
|---|---|---|---|---:|---:|---:|
| pending | - | - | - | 0.0 | 0.00 | 0.0 |
