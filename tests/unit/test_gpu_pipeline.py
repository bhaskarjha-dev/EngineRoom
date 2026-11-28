"""Offline unit tests for resumable GPU study state inspection and dry-run planning."""

from __future__ import annotations

import json
from pathlib import Path

from engineroom.pipeline import STUDY_CONFIGS, collect_pipeline_status, run_gpu_pipeline


def _seed_minimal_repo(tmp_path: Path) -> None:
    (tmp_path / "bench/workloads").mkdir(parents=True)
    (tmp_path / "eval/cases").mkdir(parents=True)
    (tmp_path / "checkpoints/Qwen--Qwen3-4B-fp8").mkdir(parents=True)
    (tmp_path / "checkpoints/Qwen--Qwen3-4B-awq").mkdir(parents=True)
    (tmp_path / "checkpoints/Qwen--Qwen3-4B-merged-lora").mkdir(parents=True)
    (tmp_path / "adapters/regulatory-extract-v1").mkdir(parents=True)
    (tmp_path / "adapters/bad-adapter-canary").mkdir(parents=True)
    (tmp_path / "deploy/registry").mkdir(parents=True)
    (tmp_path / "bench/configs/ablations").mkdir(parents=True)

    (tmp_path / "bench/workloads/citeright-rag.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "bench/workloads/dutybound-agent.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "eval/cases/extraction_500.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "checkpoints/Qwen--Qwen3-4B-fp8/model.safetensors").write_text(
        "x", encoding="utf-8"
    )
    (tmp_path / "checkpoints/Qwen--Qwen3-4B-awq/model.safetensors").write_text(
        "x", encoding="utf-8"
    )
    (tmp_path / "checkpoints/Qwen--Qwen3-4B-merged-lora/model.safetensors").write_text(
        "x", encoding="utf-8"
    )
    (tmp_path / "adapters/regulatory-extract-v1/adapter_manifest.json").write_text(
        "{}", encoding="utf-8"
    )
    (tmp_path / "adapters/bad-adapter-canary/adapter_manifest.json").write_text(
        "{}", encoding="utf-8"
    )
    (tmp_path / "deploy/registry/registry_summary.json").write_text("{}", encoding="utf-8")

    # Copy ablation YAMLs so name parsing works
    for p in Path("bench/configs/ablations").glob("*.yaml"):
        (tmp_path / "bench/configs/ablations" / p.name).write_text(
            p.read_text(encoding="utf-8"), encoding="utf-8"
        )


def test_collect_pipeline_status_and_resume_planning(tmp_path: Path) -> None:
    _seed_minimal_repo(tmp_path)

    # Zero-goodput measured smoke should be flagged for clean re-run
    smoke_dir = tmp_path / "results/study/smoke_vllm_qwen3_0.6b/2026-11-28-abc"
    smoke_dir.mkdir(parents=True)
    (smoke_dir / "study_summary.json").write_text(
        json.dumps({"name": "smoke_vllm_qwen3_0.6b", "mode": "measured", "goodput_tok_s": 0.0}),
        encoding="utf-8",
    )

    # One completed study arm should be skipped during --resume planning
    first_study = STUDY_CONFIGS[0]
    done_dir = tmp_path / "results/study" / first_study.stem / "2026-11-28-abc"
    done_dir.mkdir(parents=True)
    (done_dir / "study_summary.json").write_text(
        json.dumps({"name": first_study.stem, "mode": "measured", "goodput_tok_s": 140.0}),
        encoding="utf-8",
    )

    status = collect_pipeline_status(tmp_path)
    assert all(status["artifacts"].values())
    assert status["smoke"]["status"] == "needs_rerun_zero_goodput"
    assert status["studies"][first_study.as_posix()] == "done"

    plan = run_gpu_pipeline(phase="all", resume=True, dry_run=True, repo_root=tmp_path)
    cmds = plan["planned_commands"]
    assert any("smoke_vllm_qwen3_0.6b.yaml" in c for c in cmds)
    assert any("--mode live" in c for c in cmds)
    assert not any(first_study.name in c for c in cmds)
    assert any("adapter_vs_merged.yaml" in c for c in cmds)
