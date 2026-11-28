"""Resumable single-GPU study, quantization, parity, and evidence orchestrator."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engineroom.bench.cost import compute_serving_cost_and_breakeven
from engineroom.bench.roofline import generate_roofline_report
from engineroom.evidence import generate_evidence_report

SMOKE_CONFIG = Path("bench/configs/smoke_vllm_qwen3_0.6b.yaml")

STUDY_CONFIGS: list[Path] = [
    Path("bench/configs/study_vllm_qwen3_4b_fp8_citeright.yaml"),
    Path("bench/configs/study_vllm_qwen3_4b_awq_citeright.yaml"),
    Path("bench/configs/study_vllm_qwen3_4b_bf16_citeright.yaml"),
    Path("bench/configs/study_vllm_qwen3_4b_fp8_dutybound.yaml"),
    Path("bench/configs/study_sglang_qwen3_4b_fp8_citeright.yaml"),
    Path("bench/configs/study_sglang_qwen3_4b_fp8_dutybound.yaml"),
]

ABLATION_CONFIGS: list[Path] = [
    Path("bench/configs/ablations/prefix_caching.yaml"),
    Path("bench/configs/ablations/schema_decoding.yaml"),
    Path("bench/configs/ablations/merged_weights_bf16.yaml"),
    Path("bench/configs/ablations/adapter_vs_merged.yaml"),
    Path("bench/configs/ablations/speculative_decoding.yaml"),
]


def inspect_gpu_status() -> dict[str, Any]:
    """Query nvidia-smi for device name, memory bounds, utilization, and thermal headroom."""
    if not shutil.which("nvidia-smi"):
        return {
            "available": False,
            "gpu_name": "unavailable",
            "total_mb": 0,
            "free_mb": 0,
            "util_pct": 0,
            "temp_c": 0,
        }
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "available": False,
            "gpu_name": "unavailable",
            "total_mb": 0,
            "free_mb": 0,
            "util_pct": 0,
            "temp_c": 0,
        }
    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
    if len(parts) < 5:
        return {
            "available": False,
            "gpu_name": parts[0] if parts else "unknown",
            "total_mb": 0,
            "free_mb": 0,
            "util_pct": 0,
            "temp_c": 0,
        }
    return {
        "available": True,
        "gpu_name": parts[0],
        "total_mb": int(float(parts[1])),
        "free_mb": int(float(parts[2])),
        "util_pct": int(float(parts[3])),
        "temp_c": int(float(parts[4])),
    }


def resolve_python_runtimes() -> dict[str, str]:
    """Resolve isolated vllm, quant, and sglang Python interpreters with env-var overrides."""
    home = Path.home()
    defaults = {
        "vllm": home / ".venvs" / "engineroom-vllm" / "bin" / "python",
        "quant": home / ".venvs" / "engineroom-quant" / "bin" / "python",
        "sglang": home / ".venvs" / "engineroom-sglang" / "bin" / "python",
    }
    resolved: dict[str, str] = {}
    for key, candidate in defaults.items():
        override = os.getenv(f"ENGINEROOM_{key.upper()}_PYTHON")
        if override and Path(override).exists():
            resolved[key] = override
        elif candidate.exists():
            resolved[key] = str(candidate)
        else:
            resolved[key] = sys.executable
    return resolved


def _latest_summary_for_config(repo_root: Path, cfg_path: Path) -> dict[str, Any] | None:
    name = cfg_path.stem
    if "ablations" in cfg_path.parts:
        raw_text = (repo_root / cfg_path).read_text(encoding="utf-8")
        for ln in raw_text.splitlines():
            if ln.startswith("name:"):
                name = ln.split(":", 1)[1].strip()
                break
    candidates = sorted(
        (repo_root / "results").rglob("study_summary.json"),
        key=lambda p: p.as_posix(),
        reverse=True,
    )
    for cand in candidates:
        data = json.loads(cand.read_text(encoding="utf-8"))
        if str(data.get("name", "")) == name:
            return {
                "path": cand.relative_to(repo_root).as_posix(),
                "name": name,
                "mode": data.get("mode"),
                "goodput_tok_s": float(data.get("goodput_tok_s", 0.0) or 0.0),
                "best_p95_ttft_ms": float(data.get("best_p95_ttft_ms", 0.0) or 0.0),
            }
    return None


def collect_pipeline_status(repo_root: Path = Path(".")) -> dict[str, Any]:
    """Inspect artifacts, checkpoints, parity, studies, ablations, and report completion state."""
    root = repo_root.resolve()
    artifacts = {
        "data": (root / "bench/workloads/citeright-rag.jsonl").exists()
        and (root / "bench/workloads/dutybound-agent.jsonl").exists()
        and (root / "eval/cases/extraction_500.jsonl").exists(),
        "fp8": (root / "checkpoints/Qwen--Qwen3-4B-fp8/model.safetensors").exists(),
        "awq": (root / "checkpoints/Qwen--Qwen3-4B-awq/model.safetensors").exists(),
        "merged_lora": (root / "checkpoints/Qwen--Qwen3-4B-merged-lora/model.safetensors").exists(),
        "adapters": (root / "adapters/regulatory-extract-v1/adapter_manifest.json").exists()
        and (root / "adapters/bad-adapter-canary/adapter_manifest.json").exists()
        and (root / "deploy/registry/registry_summary.json").exists(),
    }

    smoke_info = _latest_summary_for_config(root, SMOKE_CONFIG)
    if smoke_info and smoke_info["mode"] == "measured" and smoke_info["goodput_tok_s"] > 0.0:
        smoke_status = "done"
    elif smoke_info and smoke_info["mode"] == "measured":
        smoke_status = "needs_rerun_zero_goodput"
    else:
        smoke_status = "pending"

    parity_cands = sorted(
        (root / "results/parity").rglob("parity_summary.json"),
        key=lambda p: p.as_posix(),
        reverse=True,
    )
    live_parity = None
    for pc in parity_cands:
        pdata = json.loads(pc.read_text(encoding="utf-8"))
        if pdata.get("mode") == "measured":
            live_parity = pc.relative_to(root).as_posix()
            break

    study_states: dict[str, str] = {}
    for cfg in STUDY_CONFIGS:
        info = _latest_summary_for_config(root, cfg)
        study_states[cfg.as_posix()] = (
            "done" if (info and info["mode"] == "measured") else "pending"
        )

    ablation_states: dict[str, str] = {}
    for cfg in ABLATION_CONFIGS:
        info = _latest_summary_for_config(root, cfg)
        ablation_states[cfg.as_posix()] = (
            "done" if (info and info["mode"] == "measured") else "pending"
        )

    roofline_path = root / "results/roofline/roofline.json"
    roofline_cuda = False
    if roofline_path.exists():
        rdata = json.loads(roofline_path.read_text(encoding="utf-8"))
        roofline_cuda = bool(rdata.get("hardware", {}).get("ada_12gb", {}).get("measured_cuda"))

    next_actions: list[str] = []
    if not all(artifacts.values()):
        next_actions.append("scripts/run_gpu_study.py --phase artifacts")
    if smoke_status != "done":
        next_actions.append("scripts/run_gpu_study.py --phase smoke")
    if live_parity is None:
        next_actions.append("scripts/run_gpu_study.py --phase parity")
    if any(v != "done" for v in study_states.values()):
        next_actions.append("scripts/run_gpu_study.py --phase studies")
    if any(v != "done" for v in ablation_states.values()):
        next_actions.append("scripts/run_gpu_study.py --phase ablations")

    return {
        "schema_version": "1.0.0",
        "checked_at": datetime.now(UTC).isoformat(),
        "gpu": inspect_gpu_status(),
        "runtimes": resolve_python_runtimes(),
        "artifacts": artifacts,
        "smoke": {"status": smoke_status, "detail": smoke_info},
        "live_parity": live_parity or "pending",
        "studies": study_states,
        "ablations": ablation_states,
        "roofline_measured_cuda": roofline_cuda,
        "envtest_summary_exists": (root / "results/platform/envtest_summary.json").exists(),
        "next_pending_actions": next_actions,
    }


def _run_subprocess(cmd: list[str], cwd: Path) -> None:
    proc = subprocess.run(cmd, cwd=cwd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def run_gpu_pipeline(
    *,
    phase: str = "all",
    resume: bool = True,
    clean_contended: bool = True,
    min_free_mb: int = 10500,
    max_util_pct: int = 15,
    allow_busy: bool = False,
    skip_bf16_if_tight: bool = False,
    dry_run: bool = False,
    repo_root: Path = Path("."),
) -> dict[str, Any]:
    """Execute one or all GPU phases safely with contention guards and checkpoint resume."""
    valid_phases = {
        "status",
        "artifacts",
        "smoke",
        "parity",
        "studies",
        "ablations",
        "report",
        "all",
    }
    if phase not in valid_phases:
        raise ValueError(f"Unsupported phase '{phase}'; expected one of {sorted(valid_phases)}")

    root = repo_root.resolve()
    status = collect_pipeline_status(root)
    if phase == "status":
        out = root / "results/gpu_pipeline_status.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        return status

    gpu = status["gpu"]
    needs_gpu = phase in {"smoke", "parity", "studies", "ablations", "all"} or (
        phase == "artifacts" and not status["artifacts"]["awq"]
    )
    if needs_gpu and not dry_run:
        if not gpu["available"]:
            raise RuntimeError("nvidia-smi unavailable; GPU phases require a CUDA GPU host.")
        if not allow_busy and (gpu["free_mb"] < min_free_mb or gpu["util_pct"] > max_util_pct):
            raise RuntimeError(
                f"GPU contention/headroom check failed: free={gpu['free_mb']} MiB "
                f"(need >= {min_free_mb}), util={gpu['util_pct']}% (need <= {max_util_pct}%)."
            )

    runtimes = status["runtimes"]
    vllm_py = runtimes["vllm"]
    quant_py = runtimes["quant"]
    planned_commands: list[list[str]] = []

    if phase in {"artifacts", "all"}:
        art = status["artifacts"]
        if not resume or not art["data"]:
            planned_commands.append([vllm_py, "-m", "engineroom.cli", "data"])
        if not resume or not art["fp8"]:
            planned_commands.append(
                [
                    quant_py,
                    "-m",
                    "engineroom.cli",
                    "quantize",
                    "--model-id",
                    "Qwen/Qwen3-4B",
                    "--scheme",
                    "fp8",
                ]
            )
        if not resume or not art["awq"]:
            planned_commands.append(
                [
                    quant_py,
                    "-m",
                    "engineroom.cli",
                    "quantize",
                    "--model-id",
                    "Qwen/Qwen3-4B",
                    "--scheme",
                    "awq",
                ]
            )
        if not resume or not art["adapters"] or not art["merged_lora"]:
            planned_commands.append(
                [
                    vllm_py,
                    "-m",
                    "engineroom.cli",
                    "quantize",
                    "--model-id",
                    "Qwen/Qwen3-4B",
                    "--scheme",
                    "adapters",
                ]
            )

    if phase in {"smoke", "all"} and (not resume or status["smoke"]["status"] != "done"):
        if clean_contended and not dry_run:
            shutil.rmtree(root / "results/study/smoke_vllm_qwen3_0.6b", ignore_errors=True)
        planned_commands.append(
            [vllm_py, "-m", "engineroom.cli", "bench", "--config", SMOKE_CONFIG.as_posix()]
        )

    if phase in {"parity", "all"} and (not resume or status["live_parity"] == "pending"):
        planned_commands.append(
            [vllm_py, "-m", "engineroom.cli", "eval", "--mode", "live", "--split", "test"]
        )

    tight_vram = gpu["available"] and gpu["total_mb"] > 0 and gpu["total_mb"] < 10500

    if phase in {"studies", "all"}:
        for cfg in STUDY_CONFIGS:
            if skip_bf16_if_tight and tight_vram and "_bf16_" in cfg.name:
                continue
            if not resume or status["studies"][cfg.as_posix()] != "done":
                planned_commands.append(
                    [vllm_py, "-m", "engineroom.cli", "bench", "--config", cfg.as_posix()]
                )

    if phase in {"ablations", "all"}:
        for cfg in ABLATION_CONFIGS:
            if (
                skip_bf16_if_tight
                and tight_vram
                and ("bf16" in cfg.name or cfg.name == "adapter_vs_merged.yaml")
            ):
                continue
            if not resume or status["ablations"][cfg.as_posix()] != "done":
                planned_commands.append(
                    [vllm_py, "-m", "engineroom.cli", "bench", "--config", cfg.as_posix()]
                )

    if dry_run:
        return {
            "dry_run": True,
            "phase": phase,
            "planned_commands": [" ".join(c) for c in planned_commands],
            "status": status,
        }

    for cmd in planned_commands:
        _run_subprocess(cmd, root)

    if phase in {"report", "all"}:
        generate_roofline_report(
            study_results_root=root / "results/study",
            out_dir=root / "results/roofline",
            doc_path=root / "docs/roofline.md",
        )
        compute_serving_cost_and_breakeven(
            study_results_root=root / "results/study",
            out_dir=root / "results/cost",
            session_log_path=root / "docs/ops/session-log.md",
        )
        generate_evidence_report(repo_root=root)

    updated = collect_pipeline_status(root)
    out = root / "results/gpu_pipeline_status.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    return updated
