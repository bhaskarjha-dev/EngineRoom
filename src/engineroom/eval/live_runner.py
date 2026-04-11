"""Live single-GPU BF16 vs FP8 vs AWQ parity evaluation runner over the 500-item extraction suite."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

from engineroom.bench.runner import _wait_for_server
from engineroom.eval.dataset import load_extraction_cases
from engineroom.eval.gate import evaluate_endpoint_on_cases, run_parity_from_prediction_files


def _run_arm_on_vllm(
    *,
    arm_name: str,
    model_path: str,
    served_name: str,
    cases_path: Path,
    split: str,
    port: int,
    out_preds_path: Path,
    max_cases: int | None = None,
) -> Path:
    cases = load_extraction_cases(cases_path, split=split)
    if max_cases is not None:
        cases = cases[:max_cases]

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_path,
        "--served-model-name",
        served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "1664",
        "--max-num-seqs",
        "16",
        "--gpu-memory-utilization",
        "0.82",
    ]
    log_path = out_preds_path.with_suffix(".engine.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True)
        try:
            _wait_for_server(f"http://127.0.0.1:{port}", proc, timeout_s=240.0)
            # Quick warmup
            httpx.post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json={
                    "model": served_name,
                    "messages": [{"role": "user", "content": "Reply with {}."}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                },
                timeout=30.0,
            ).raise_for_status()
            preds = asyncio.run(
                evaluate_endpoint_on_cases(
                    cases=cases,
                    base_url=f"http://127.0.0.1:{port}/v1",
                    model=served_name,
                    concurrency=8,
                )
            )
            out_preds_path.write_text(json.dumps(preds, indent=2), encoding="utf-8")
            return out_preds_path
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()


def run_live_quantized_parity(
    *,
    base_model: str = "Qwen/Qwen3-4B",
    dataset_path: Path = Path("eval/cases/extraction_500.jsonl"),
    split: str = "test",
    max_cases: int | None = None,
    port: int = 8010,
) -> dict[str, Any]:
    """Evaluate BF16 (with A/A repeat), FP8, and AWQ W4A16 on local Ada GPU and run parity gate."""
    slug = base_model.replace("/", "--")
    raw_dir = Path("results/live_raw/parity")
    raw_dir.mkdir(parents=True, exist_ok=True)

    bf16_preds = _run_arm_on_vllm(
        arm_name="bf16",
        model_path=base_model,
        served_name=base_model,
        cases_path=dataset_path,
        split=split,
        port=port,
        out_preds_path=raw_dir / "bf16_preds.json",
        max_cases=max_cases,
    )
    bf16_aa_preds = _run_arm_on_vllm(
        arm_name="bf16_aa",
        model_path=base_model,
        served_name=base_model,
        cases_path=dataset_path,
        split=split,
        port=port,
        out_preds_path=raw_dir / "bf16_aa_preds.json",
        max_cases=max_cases,
    )

    fp8_dir = Path("checkpoints") / f"{slug}-fp8"
    fp8_preds = (
        _run_arm_on_vllm(
            arm_name="fp8",
            model_path=str(fp8_dir),
            served_name=f"{base_model}-fp8",
            cases_path=dataset_path,
            split=split,
            port=port,
            out_preds_path=raw_dir / "fp8_preds.json",
            max_cases=max_cases,
        )
        if fp8_dir.exists()
        else None
    )

    awq_dir = Path("checkpoints") / f"{slug}-awq"
    awq_preds = (
        _run_arm_on_vllm(
            arm_name="awq",
            model_path=str(awq_dir),
            served_name=f"{base_model}-awq",
            cases_path=dataset_path,
            split=split,
            port=port,
            out_preds_path=raw_dir / "awq_preds.json",
            max_cases=max_cases,
        )
        if awq_dir.exists()
        else None
    )

    return run_parity_from_prediction_files(
        dataset_path=dataset_path,
        bf16_preds_path=bf16_preds,
        fp8_preds_path=fp8_preds,
        awq_preds_path=awq_preds,
        bf16_aa_preds_path=bf16_aa_preds,
        model_id=base_model,
        split=split,
    )
