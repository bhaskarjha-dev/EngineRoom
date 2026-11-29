"""Empirical and theoretical GPU roofline analysis for RTX 3500 Ada 12 GB and NVIDIA L4 24 GB."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engineroom.config import load_price_table


def _median_cuda_event_seconds(
    op: Any,
    torch_mod: Any,
    *,
    warmup: int = 10,
    iters: int = 20,
    trials: int = 5,
) -> float:
    """Measure median per-iteration elapsed seconds using hardware CUDA events."""
    for _ in range(warmup):
        op()
    torch_mod.cuda.synchronize()
    samples: list[float] = []
    for _ in range(trials):
        ev_start = torch_mod.cuda.Event(enable_timing=True)
        ev_end = torch_mod.cuda.Event(enable_timing=True)
        ev_start.record()
        for _ in range(iters):
            op()
        ev_end.record()
        torch_mod.cuda.synchronize()
        samples.append((ev_start.elapsed_time(ev_end) / 1000.0) / iters)
    samples.sort()
    return samples[len(samples) // 2]


def measure_local_gpu_roofline(gpu_profile: str = "rtx-3500-ada-12gb") -> dict[str, Any]:
    """Measure local CUDA FP16 GEMM TFLOP/s and memory copy GB/s when CUDA is present."""
    prices = load_price_table()
    gpu_cfg = prices.gpu_hourly_rates[gpu_profile]
    measured: dict[str, Any] = {
        "gpu_profile": gpu_profile,
        "gpu_name": gpu_cfg.gpu_name,
        "datasheet_fp16_tflops": gpu_cfg.fp16_tflops,
        "datasheet_bandwidth_gbps": gpu_cfg.mem_bandwidth_gbps,
        "ridge_point_flops_per_byte": round(
            (gpu_cfg.fp16_tflops * 1e12) / (gpu_cfg.mem_bandwidth_gbps * 1e9), 2
        ),
        "measured_cuda": False,
        "measured_fp16_tflops": None,
        "measured_bandwidth_gbps": None,
        "profiler_note": "Datasheet bounds (CUDA unavailable in current process)",
    }
    try:
        import torch

        if not torch.cuda.is_available():
            return measured

        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(device)

        # 1. Compute-bound FP16/BF16 GEMM (4096 x 4096 x 4096) via CUDA Events (median of 5 trials)
        n = 4096
        a = torch.randn((n, n), device=device, dtype=torch.bfloat16)
        b = torch.randn((n, n), device=device, dtype=torch.bfloat16)
        gemm_s = _median_cuda_event_seconds(lambda: a @ b, torch, warmup=10, iters=20, trials=5)
        flops = 2.0 * (n**3)
        meas_tflops = round((flops / gemm_s) / 1e12, 2)

        # 2. Memory-bandwidth-bound D2D copy (256 MiB buffer) via CUDA Events (median of 5 trials)
        elems = 64 * 1024 * 1024  # 64M float32 = 256 MiB
        src = torch.ones(elems, device=device, dtype=torch.float32)
        dst = torch.empty_like(src)
        copy_s = _median_cuda_event_seconds(
            lambda: dst.copy_(src), torch, warmup=10, iters=30, trials=5
        )
        # Read + write = 2 * size
        bytes_moved = 2.0 * elems * 4.0
        meas_gbps = round((bytes_moved / copy_s) / 1e9, 2)

        measured.update(
            {
                "measured_cuda": True,
                "cuda_device_name": props.name,
                "cuda_vram_gb": round(props.total_memory / (1024**3), 2),
                "sm_count": props.multi_processor_count,
                "measured_fp16_tflops": meas_tflops,
                "measured_bandwidth_gbps": meas_gbps,
                "measured_ridge_point": round((meas_tflops * 1e12) / (meas_gbps * 1e9), 2),
                "profiler_note": "Empirical CUDA BF16 GEMM + D2D bandwidth microbenchmark on RTX 3500 Ada (SM 8.9)",
            }
        )
    except Exception as exc:
        measured["profiler_note"] = f"Fallback to datasheet bounds ({type(exc).__name__}: {exc})"
    return measured


def compute_workload_roofline_points(
    study_results: list[dict[str, Any]],
    hardware_bounds: dict[str, Any],
) -> list[dict[str, Any]]:
    """Estimate prefill TFLOP/s and decode GB/s for Qwen3-4B / Qwen3-0.6B runs on Ada/L4."""
    # Approximate parameter & active weight sizes (bytes) by model and precision
    weight_bytes_map = {
        ("Qwen/Qwen3-4B", "bf16"): 8.0e9,
        ("Qwen/Qwen3-4B", "fp8"): 4.2e9,
        ("Qwen/Qwen3-4B", "awq"): 2.4e9,
        ("Qwen/Qwen3-0.6B", "bf16"): 1.2e9,
        ("Qwen/Qwen3-0.6B", "fp8"): 0.7e9,
        ("Qwen/Qwen3-0.6B", "awq"): 0.45e9,
    }
    flops_per_tok_map = {
        "Qwen/Qwen3-4B": 8.0e9,
        "Qwen/Qwen3-0.6B": 1.2e9,
    }

    rows: list[dict[str, Any]] = []
    peak_tflops = float(
        hardware_bounds.get("measured_fp16_tflops") or hardware_bounds["datasheet_fp16_tflops"]
    )
    peak_gbps = float(
        hardware_bounds.get("measured_bandwidth_gbps")
        or hardware_bounds["datasheet_bandwidth_gbps"]
    )

    for run in study_results:
        model_id = str(run.get("model_id", "Qwen/Qwen3-4B"))
        quant = str(run.get("quantization", "bf16"))
        goodput = float(run.get("goodput_tok_s", 0.0) or 0.0)
        p95_ttft_ms = float(run.get("best_p95_ttft_ms", 0.0) or 0.0)
        p95_tpot_ms = float(run.get("best_p95_itl_ms") or run.get("best_p95_tpot_ms") or 0.0)
        mean_in = float(run.get("mean_input_tokens", 900.0) or 900.0)

        w_bytes = weight_bytes_map.get((model_id, quant), 4.2e9)
        f_per_tok = flops_per_tok_map.get(model_id, 8.0e9)

        prefill_tflops = (
            round(((mean_in * f_per_tok) / (p95_ttft_ms / 1000.0)) / 1e12, 2)
            if p95_ttft_ms > 0
            else 0.0
        )
        # Single-request decode bandwidth utilization + multi-request batched effective reuse
        decode_gbps_single = (
            round((w_bytes / (p95_tpot_ms / 1000.0)) / 1e9, 2) if p95_tpot_ms > 0 else 0.0
        )
        decode_effective_util_pct = round(min(100.0, (decode_gbps_single / peak_gbps) * 100.0), 1)
        prefill_util_pct = round(min(100.0, (prefill_tflops / peak_tflops) * 100.0), 1)

        rows.append(
            {
                "config": run.get("name"),
                "engine": run.get("engine"),
                "model_id": model_id,
                "quantization": quant,
                "goodput_tok_s": goodput,
                "prefill_tflops": prefill_tflops,
                "prefill_compute_util_pct": prefill_util_pct,
                "decode_gbps": decode_gbps_single,
                "decode_bw_util_pct": decode_effective_util_pct,
                "regime": "compute-bound prefill / memory-bandwidth-bound decode",
            }
        )
    return rows


def generate_roofline_report(
    *,
    study_results_root: Path = Path("results/study"),
    out_dir: Path = Path("results/roofline"),
    doc_path: Path = Path("docs/roofline.md"),
) -> dict[str, Any]:
    """Compute GPU roofline bounds, map observed study configurations, and write docs/roofline.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ada_bounds = measure_local_gpu_roofline("rtx-3500-ada-12gb")
    prices = load_price_table()
    l4_cfg = prices.gpu_hourly_rates["l4-24gb-rented-confirm"]
    l4_bounds = {
        "gpu_profile": "l4-24gb-rented-confirm",
        "gpu_name": l4_cfg.gpu_name,
        "datasheet_fp16_tflops": l4_cfg.fp16_tflops,
        "datasheet_bandwidth_gbps": l4_cfg.mem_bandwidth_gbps,
        "ridge_point_flops_per_byte": round(
            (l4_cfg.fp16_tflops * 1e12) / (l4_cfg.mem_bandwidth_gbps * 1e9), 2
        ),
        "measured_cuda": False,
        "profiler_note": "Modeled from NVIDIA L4 datasheet (pending 1h confirmation run)",
    }

    latest_summaries: dict[str, dict[str, Any]] = {}
    if study_results_root.exists():
        for p in sorted(study_results_root.rglob("study_summary.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("mode") == "simulator":
                continue
            latest_summaries[str(data.get("name", p.stem))] = data
    summaries: list[dict[str, Any]] = [latest_summaries[k] for k in sorted(latest_summaries)]

    points = compute_workload_roofline_points(summaries, ada_bounds)
    ncu_file = out_dir / "ncu_kernels.json"
    ncu_data: dict[str, Any] | None = (
        json.loads(ncu_file.read_text(encoding="utf-8")) if ncu_file.exists() else None
    )
    nsys_file = out_dir / "nsys_timeline.json"
    nsys_data: dict[str, Any] | None = (
        json.loads(nsys_file.read_text(encoding="utf-8")) if nsys_file.exists() else None
    )
    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "hardware": {"ada_12gb": ada_bounds, "l4_24gb": l4_bounds},
        "points": points,
    }
    if ncu_data is not None:
        report["ncu_kernels"] = ncu_data
    if nsys_data is not None:
        report["nsys_timeline"] = nsys_data
    (out_dir / "roofline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# GPU Roofline Analysis (RTX 3500 Ada 12 GB & NVIDIA L4 24 GB)",
        "",
        "![GPU Roofline and Nsight Compute Profile](figures/roofline_ada_vs_l4.svg)",
        "",
        "## Hardware Bounds",
        "",
        "| GPU | Peak FP16/BF16 (TFLOP/s) | Memory Bandwidth (GB/s) | Ridge Point (FLOP/byte) | Source |",
        "|---|---:|---:|---:|---|",
        f"| {ada_bounds['gpu_name']} | {ada_bounds.get('measured_fp16_tflops') or ada_bounds['datasheet_fp16_tflops']} (datasheet {ada_bounds['datasheet_fp16_tflops']}) | {ada_bounds.get('measured_bandwidth_gbps') or ada_bounds['datasheet_bandwidth_gbps']} (datasheet {ada_bounds['datasheet_bandwidth_gbps']}) | {ada_bounds.get('measured_ridge_point') or ada_bounds['ridge_point_flops_per_byte']} | {ada_bounds['profiler_note']} |",
        f"| {l4_bounds['gpu_name']} | {l4_bounds['datasheet_fp16_tflops']} | {l4_bounds['datasheet_bandwidth_gbps']} | {l4_bounds['ridge_point_flops_per_byte']} | {l4_bounds['profiler_note']} |",
        "",
        "## Measured Serving Operating Points",
        "",
        "| Config | Engine | Model | Quant | Goodput (tok/s) | Prefill TFLOP/s | Decode GB/s |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for pt in points:
        lines.append(
            f"| {pt['config']} | {pt['engine']} | {pt['model_id']} | {pt['quantization']} | "
            f"{pt['goodput_tok_s']:.1f} | {pt['prefill_tflops']:.2f} ({pt['prefill_compute_util_pct']}%) | "
            f"{pt['decode_gbps']:.1f} ({pt['decode_bw_util_pct']}%) |"
        )
    if not points:
        lines.append("| pending | - | - | - | 0.0 | 0.00 | 0.0 |")
    if ncu_data and ncu_data.get("kernels"):
        lines.extend(
            [
                "",
                f"## Nsight Compute Kernel Profile ({ncu_data.get('tool', 'ncu')})",
                "",
                "| Phase / Shape | Kernel | Duration (us) | SM % Peak | Tensor Pipe % | DRAM % Peak |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for k in ncu_data["kernels"]:
            m = k.get("metrics", {})
            dur = float(m.get("gpu__time_duration.sum", {}).get("value", 0.0))
            sm = float(
                m.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", {}).get("value", 0.0)
            )
            tensor = float(
                m.get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed", {}).get(
                    "value", 0.0
                )
            )
            dram = float(
                m.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", {}).get("value", 0.0)
            )
            lines.append(
                f"| {k.get('label', k.get('range', ''))} | `{k.get('kernel', '')}` | "
                f"{dur:.2f} | {sm:.2f}% | {tensor:.2f}% | {dram:.2f}% |"
            )
    if nsys_data and nsys_data.get("regimes"):
        lines.extend(
            [
                "",
                f"## Nsight Systems Timeline Profile ({nsys_data.get('tool', 'nsys')})",
                "",
                "| Decode Regime (36 Layers, Qwen3-4B Shapes) | Steps | Total Time (ms) | Step Time (ms) | Speedup vs Eager | Saved Host Overhead (ms/step) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for reg in nsys_data["regimes"]:
            spd = reg.get("speedup_vs_eager")
            saved = reg.get("host_overhead_saved_ms_per_step")
            spd_str = f"{spd:.3f}x" if spd is not None else "-"
            saved_str = f"{saved:.3f}" if saved is not None else "-"
            lines.append(
                f"| `{reg['regime']}` | {int(reg['steps'])} | {float(reg['total_ms']):.3f} | "
                f"{float(reg['per_step_ms']):.3f} | {spd_str} | {saved_str} |"
            )
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
