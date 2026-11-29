"""Capture NVIDIA Nsight Systems (nsys) timeline metrics for Qwen3-4B CUDA Graph vs eager decode."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _run_target(steps: int = 20) -> None:
    """Execute 36-layer Qwen3-4B-shaped decode under NVTX markers for nsys profiling."""
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for nsys target profiling")

    torch.cuda.init()
    hidden = 2560
    q_dim = 4096
    kv_dim = 1024
    inter = 9728
    layers = 36

    weights = {
        "q": torch.randn(q_dim, hidden, dtype=torch.bfloat16, device="cuda"),
        "k": torch.randn(kv_dim, hidden, dtype=torch.bfloat16, device="cuda"),
        "v": torch.randn(kv_dim, hidden, dtype=torch.bfloat16, device="cuda"),
        "o": torch.randn(hidden, q_dim, dtype=torch.bfloat16, device="cuda"),
        "gate": torch.randn(inter, hidden, dtype=torch.bfloat16, device="cuda"),
        "up": torch.randn(inter, hidden, dtype=torch.bfloat16, device="cuda"),
        "down": torch.randn(hidden, inter, dtype=torch.bfloat16, device="cuda"),
    }

    def step_fn(x: Any) -> Any:
        cur = x
        for _ in range(layers):
            q = F.linear(cur, weights["q"])
            _k = F.linear(cur, weights["k"])
            _v = F.linear(cur, weights["v"])
            attn_out = F.linear(q, weights["o"])
            cur = cur + attn_out
            mlp_out = F.linear(
                F.silu(F.linear(cur, weights["gate"])) * F.linear(cur, weights["up"]),
                weights["down"],
            )
            cur = cur + mlp_out
        return cur

    for batch in (1, 16):
        x = torch.randn(batch, hidden, dtype=torch.bfloat16, device="cuda") * 0.01
        for _ in range(5):
            _ = step_fn(x)
        torch.cuda.synchronize()

        torch.cuda.nvtx.range_push(f"decode_b{batch}_eager_36layers")
        for _ in range(steps):
            _ = step_fn(x)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()

        g_in = x.clone()
        g_out = torch.empty_like(g_in)
        cap_stream = torch.cuda.Stream()
        cap_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap_stream):
            for _ in range(3):
                _ = step_fn(g_in)
        torch.cuda.current_stream().wait_stream(cap_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out.copy_(step_fn(g_in))
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()

        torch.cuda.nvtx.range_push(f"decode_b{batch}_cudagraph_36layers")
        for _ in range(steps):
            graph.replay()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()


def _find_nsys() -> str:
    env_bin = os.getenv("NSYS_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    which = shutil.which("nsys")
    if which:
        return which
    for cand in sorted(Path("/usr/local").glob("cuda*/bin/nsys"), reverse=True):
        if cand.exists():
            return str(cand)
    raise FileNotFoundError("nsys binary not found in PATH or /usr/local/cuda*/bin")


def _parse_csv_section(raw_text: str, required_headers: set[str]) -> list[dict[str, str]]:
    lines = raw_text.splitlines()
    for idx, line in enumerate(lines):
        cols = [c.strip() for c in line.split(",")]
        if required_headers.issubset(set(cols)):
            block = [line]
            for follow in lines[idx + 1 :]:
                if (
                    not follow.strip()
                    or follow.startswith("Processing [")
                    or follow.startswith("SKIPPED:")
                ):
                    break
                block.append(follow)
            reader = csv.DictReader(io.StringIO("\n".join(block)))
            return [{k.strip(): v.strip() for k, v in row.items() if k} for row in reader]
    return []


def run_nsys_capture(
    *,
    python_bin: Path,
    rep_path: Path,
    out_json: Path,
    steps: int = 20,
) -> dict[str, Any]:
    """Run nsys profile and nsys stats and emit structured timeline JSON."""
    nsys_bin = _find_nsys()
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    ver_proc = subprocess.run([nsys_bin, "--version"], capture_output=True, text=True, check=True)
    nsys_version = (ver_proc.stdout or ver_proc.stderr).strip().splitlines()[-1]

    gpu_proc = subprocess.run(
        [str(python_bin), "-c", "import torch; print(torch.cuda.get_device_name(0))"],
        capture_output=True,
        text=True,
        check=True,
    )
    gpu_name = gpu_proc.stdout.strip().splitlines()[-1]

    base_out = rep_path.with_suffix("")
    subprocess.run(
        [
            nsys_bin,
            "profile",
            "-f",
            "true",
            "-o",
            str(base_out),
            "-t",
            "cuda,nvtx",
            "--cuda-graph-trace=node",
            str(python_bin),
            __file__,
            "--target",
            "--steps",
            str(steps),
        ],
        check=True,
    )

    stats_proc = subprocess.run(
        [nsys_bin, "stats", "-f", "csv", "-r", "nvtx_sum,cuda_api_sum", str(rep_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    raw_stats = stats_proc.stdout
    nvtx_rows = _parse_csv_section(raw_stats, {"Range", "Total Time (ns)", "Instances"})
    api_rows = _parse_csv_section(raw_stats, {"Name", "Total Time (ns)", "Num Calls"})

    regimes: list[dict[str, Any]] = []
    per_regime_ms: dict[str, float] = {}
    for row in nvtx_rows:
        range_name = row.get("Range", "").lstrip(":")
        total_ns = float(row.get("Total Time (ns)", "0") or 0.0)
        total_ms = round(total_ns / 1e6, 3)
        per_step_ms = round(total_ms / float(steps), 3)
        per_regime_ms[range_name] = per_step_ms
        regimes.append(
            {
                "regime": range_name,
                "steps": steps,
                "total_ms": total_ms,
                "per_step_ms": per_step_ms,
            }
        )

    for item in regimes:
        name = str(item["regime"])
        if "cudagraph" in name:
            eager_name = name.replace("cudagraph", "eager")
            eager_ms = per_regime_ms.get(eager_name, 0.0)
            cg_ms = float(item["per_step_ms"])
            if eager_ms > 0 and cg_ms > 0:
                item["speedup_vs_eager"] = round(eager_ms / cg_ms, 3)
                item["host_overhead_saved_ms_per_step"] = round(eager_ms - cg_ms, 3)

    tracked_apis = {
        "cudaLaunchKernel",
        "cudaGraphLaunch_v10000",
        "cudaGraphInstantiateWithFlags_v11040",
        "cudaDeviceSynchronize",
        "cuLibraryLoadData",
    }
    api_summary: list[dict[str, Any]] = []
    for row in api_rows:
        api_name = row.get("Name", "")
        if api_name in tracked_apis:
            api_summary.append(
                {
                    "api": api_name,
                    "calls": int(float(row.get("Num Calls", "0") or 0)),
                    "total_ms": round(float(row.get("Total Time (ns)", "0") or 0.0) / 1e6, 3),
                    "avg_us": round(float(row.get("Avg (ns)", "0") or 0.0) / 1e3, 2),
                }
            )

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "captured_at": datetime.now(UTC).isoformat(),
        "tool": nsys_version,
        "gpu_name": gpu_name,
        "model_shape": (
            "Qwen/Qwen3-4B (36 layers, hidden=2560, intermediate=9728, q=4096, kv=1024)"
        ),
        "steps_per_regime": steps,
        "report_file": rep_path.as_posix(),
        "regimes": regimes,
        "cuda_api_summary": api_summary,
        "note": (
            "WSL2 WDDM exposes host CUDA API, NVTX ranges, and CUDA Graph capture/launch timing "
            "to nsys while omitting GPU hardware kernel timestamps (captured separately via ncu)."
        ),
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile Qwen3-4B CUDA Graph vs eager via nsys.")
    parser.add_argument("--target", action="store_true", help="Run internal GPU workload target.")
    parser.add_argument("--steps", type=int, default=20, help="Measured steps per regime.")
    parser.add_argument(
        "--python-bin",
        type=Path,
        default=Path("/root/.venvs/engineroom-vllm/bin/python"),
        help="Python binary with PyTorch CUDA.",
    )
    parser.add_argument(
        "--rep-path",
        type=Path,
        default=Path("results/roofline/ada_qwen3_timeline.nsys-rep"),
        help="Output .nsys-rep path (gitignored).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("results/roofline/nsys_timeline.json"),
        help="Structured summary JSON path.",
    )
    args = parser.parse_args()

    if args.target:
        _run_target(steps=args.steps)
        return 0

    summary = run_nsys_capture(
        python_bin=args.python_bin,
        rep_path=args.rep_path,
        out_json=args.out_json,
        steps=args.steps,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
