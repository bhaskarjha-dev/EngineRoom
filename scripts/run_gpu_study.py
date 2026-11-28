"""CLI wrapper for resuming or inspecting EngineRoom GPU benchmarks cleanly across hosts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from engineroom.pipeline import run_gpu_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="EngineRoom resumable GPU study orchestrator.")
    parser.add_argument(
        "--phase",
        default="all",
        choices=["status", "artifacts", "smoke", "parity", "studies", "ablations", "report", "all"],
        help="Pipeline stage to inspect or run",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip completed measured stages and resume remaining work (default: True)",
    )
    parser.add_argument(
        "--min-free-mb",
        type=int,
        default=10500,
        help="Minimum free GPU VRAM (MiB) required before launching GPU workloads",
    )
    parser.add_argument(
        "--max-util-pct",
        type=int,
        default=15,
        help="Maximum background GPU utilization allowed before launching workloads",
    )
    parser.add_argument(
        "--allow-busy",
        action="store_true",
        help="Bypass GPU headroom/contention preflight checks",
    )
    parser.add_argument(
        "--skip-bf16-if-tight",
        action="store_true",
        help="Skip Qwen3-4B BF16 arms automatically if host GPU has < 10.5 GB total VRAM",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands and pipeline status without executing",
    )
    args = parser.parse_args()

    res = run_gpu_pipeline(
        phase=args.phase,
        resume=args.resume,
        min_free_mb=args.min_free_mb,
        max_util_pct=args.max_util_pct,
        allow_busy=args.allow_busy,
        skip_bf16_if_tight=args.skip_bf16_if_tight,
        dry_run=args.dry_run,
        repo_root=Path("."),
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
