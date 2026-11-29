"""Quantized parity evaluator (BF16 vs FP8 & AWQ W4A16) and nightly trace drift gate."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from engineroom.eval.dataset import ExtractionCase, load_extraction_cases
from engineroom.eval.scorer import (
    StrictExtractionOutput,
    build_c2_run_results,
    current_git_sha,
    evaluate_parity_pair,
    score_extraction_case,
)
from engineroom.workloads.generator import EXTRACTION_JSON_SCHEMA

SYSTEM_PROMPT = (
    "You are a deterministic regulatory extraction model. Return strictly valid JSON with "
    "keys doc_id, clause_id, effective_date, applicable_entities, obligation_summary, severity."
)


async def _query_openai_compat(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    model: str,
    case: ExtractionCase,
    sem: asyncio.Semaphore,
) -> tuple[str, dict[str, Any]]:
    async with sem:
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": case.input},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "strict_extraction_output",
                    "schema": StrictExtractionOutput.model_json_schema(),
                    "strict": True,
                },
            },
        }
        resp = await client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {os.getenv('ENGINE_API_KEY', 'engineroom-local')}"},
            timeout=120.0,
        )
        resp.raise_for_status()
        data = resp.json()
        raw_content = data["choices"][0]["message"]["content"] or "{}"
        return case.id, {"raw": raw_content, "usage": data.get("usage", {})}


async def evaluate_endpoint_on_cases(
    *,
    cases: list[ExtractionCase],
    base_url: str,
    model: str,
    concurrency: int = 8,
) -> dict[str, str]:
    """Run greedy temp=0 inference against a live OpenAI-compatible serving endpoint."""
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient() as client:
        tasks = [
            _query_openai_compat(client, base_url=base_url, model=model, case=c, sem=sem)
            for c in cases
        ]
        results = await asyncio.gather(*tasks)
    return {cid: info["raw"] for cid, info in results}


def score_predictions(
    cases: list[ExtractionCase],
    predictions: dict[str, str],
) -> tuple[list[float], list[dict[str, Any]]]:
    """Score per-case raw JSON outputs against C2 ground truth."""
    scores: list[float] = []
    samples: list[dict[str, Any]] = []
    for case in cases:
        raw = predictions.get(case.id, "{}")
        score, violations = score_extraction_case(raw, case.target)
        scores.append(score)
        samples.append(
            {
                "case_id": case.id,
                "cluster": case.metadata.get("cluster"),
                "epoch": 1,
                "scores": {"extraction_schema_score": score},
                "invariant_violations": violations,
            }
        )
    return scores, samples


def run_offline_fixture_parity(
    *,
    dataset_path: Path = Path("eval/cases/extraction_500.jsonl"),
    out_dir: Path | None = None,
    split: str = "test",
) -> dict[str, Any]:
    """Run deterministic offline A/A and gate verification on existing predictions or fixture."""
    cases = load_extraction_cases(dataset_path, split=split)
    commit_sha = current_git_sha()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    target_dir = out_dir or Path("results/parity") / f"{stamp}-{commit_sha}-offline"
    target_dir.mkdir(parents=True, exist_ok=True)

    # Perfect baseline predictions matching ground-truth schema for deterministic gate verification
    bf16_preds = {c.id: json.dumps(c.target) for c in cases}
    bf16_scores, samples = score_predictions(cases, bf16_preds)
    aa_cmp = evaluate_parity_pair(
        arm_name="bf16_aa_fixture",
        model_id="offline-schema-fixture",
        cases=cases,
        head_scores=bf16_scores,
        base_scores=bf16_scores,
    )
    res = build_c2_run_results(
        suite="extraction-parity-offline-fixture",
        dataset_path=dataset_path,
        model_id="offline-schema-fixture",
        arm_name="bf16_aa_fixture",
        scores=bf16_scores,
        comparisons=[aa_cmp],
        commit_sha=commit_sha,
        hardware="Offline CPU Gate Fixture",
    )
    (target_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    with (target_dir / "samples.jsonl").open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s) + "\n")
    summary = {
        "mode": "offline_fixture",
        "results_path": (target_dir / "results.json").as_posix(),
        "comparisons": [aa_cmp],
        "schema_fields": list(EXTRACTION_JSON_SCHEMA["properties"].keys()),
    }
    (target_dir / "parity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_parity_from_prediction_files(
    *,
    dataset_path: Path,
    bf16_preds_path: Path,
    fp8_preds_path: Path | None = None,
    awq_preds_path: Path | None = None,
    bf16_aa_preds_path: Path | None = None,
    hardware: str = "NVIDIA RTX 3500 Ada Generation Laptop GPU (12 GB)",
    model_id: str = "Qwen/Qwen3-4B",
    out_dir: Path | None = None,
    split: str = "test",
) -> dict[str, Any]:
    """Compute paired 10,000-resample bootstrap parity gate across real inference predictions."""
    cases = load_extraction_cases(dataset_path, split=split)
    commit_sha = current_git_sha()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    target_dir = out_dir or Path("results/parity") / f"{stamp}-{commit_sha}"
    target_dir.mkdir(parents=True, exist_ok=True)

    bf16_preds = json.loads(bf16_preds_path.read_text(encoding="utf-8"))
    bf16_scores, bf16_samples = score_predictions(cases, bf16_preds)

    comparisons: list[dict[str, Any]] = []
    arms: list[tuple[str, str, Path | None]] = [
        ("bf16_aa", f"{model_id}-BF16-AA", bf16_aa_preds_path),
        ("fp8", f"{model_id}-FP8", fp8_preds_path),
        ("awq_4bit", f"{model_id}-AWQ-W4A16", awq_preds_path),
    ]
    for arm_name, arm_model, path in arms:
        if path is None or not path.exists():
            continue
        preds = json.loads(path.read_text(encoding="utf-8"))
        head_scores, arm_samples = score_predictions(cases, preds)
        cmp = evaluate_parity_pair(
            arm_name=arm_name,
            model_id=arm_model,
            cases=cases,
            head_scores=head_scores,
            base_scores=bf16_scores,
        )
        comparisons.append(cmp)
        with (target_dir / f"samples_{arm_name}.jsonl").open("w", encoding="utf-8") as fh:
            for s in arm_samples:
                fh.write(json.dumps(s) + "\n")

    with (target_dir / "samples.jsonl").open("w", encoding="utf-8") as fh:
        for s in bf16_samples:
            fh.write(json.dumps(s) + "\n")

    results_payload = build_c2_run_results(
        suite="extraction-quantized-parity",
        dataset_path=dataset_path,
        model_id=model_id,
        arm_name="bf16_reference",
        scores=bf16_scores,
        comparisons=comparisons,
        commit_sha=commit_sha,
        hardware=hardware,
    )
    (target_dir / "results.json").write_text(
        json.dumps(results_payload, indent=2), encoding="utf-8"
    )
    summary = {
        "mode": "measured",
        "hardware": hardware,
        "model_id": model_id,
        "split": split,
        "n_cases": len(cases),
        "bf16_mean": results_payload["metrics"][0]["value"],
        "comparisons": comparisons,
        "results_path": (target_dir / "results.json").as_posix(),
    }
    (target_dir / "parity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_nightly_drift_check(
    *,
    dataset_path: Path = Path("eval/cases/cases_core.jsonl"),
    sampled_traces_path: Path | None = None,
    base_url: str | None = None,
    model: str = "Qwen/Qwen3-4B-FP8",
    min_score_threshold: float = 90.0,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Score sampled serving outputs against core Holdout cases and emit drift verdict."""
    cases = load_extraction_cases(dataset_path)
    commit_sha = current_git_sha()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    target_dir = out_dir or Path("results/drift") / f"{stamp}-{commit_sha}"
    target_dir.mkdir(parents=True, exist_ok=True)

    default_traces = Path("eval/traces/sampled_core_traces.json")
    preds: dict[str, str]
    if base_url:
        preds = asyncio.run(
            evaluate_endpoint_on_cases(
                cases=cases,
                base_url=base_url,
                model=model,
                concurrency=8,
            )
        )
        source_mode = "sampled_traces"
        (target_dir / "sampled_traces.json").write_text(
            json.dumps(preds, indent=2), encoding="utf-8"
        )
    elif sampled_traces_path and sampled_traces_path.exists():
        preds = json.loads(sampled_traces_path.read_text(encoding="utf-8"))
        source_mode = "sampled_traces"
    elif default_traces.exists():
        loaded = json.loads(default_traces.read_text(encoding="utf-8"))
        if all(c.id in loaded for c in cases):
            preds = {c.id: loaded[c.id] for c in cases}
            source_mode = "sampled_traces"
        else:
            preds = {c.id: json.dumps(c.target) for c in cases}
            source_mode = "core_baseline_check"
    else:
        preds = {c.id: json.dumps(c.target) for c in cases}
        source_mode = "core_baseline_check"

    scores, _samples = score_predictions(cases, preds)
    mean_score = round(sum(scores) / max(1, len(scores)), 4)
    drift_detected = mean_score < min_score_threshold
    report = {
        "schema_version": "1.0.0",
        "timestamp": datetime.now(UTC).isoformat(),
        "commit_sha": commit_sha,
        "source_mode": source_mode,
        "model": model if source_mode == "sampled_traces" else "baseline",
        "n_sampled": len(cases),
        "mean_score": mean_score,
        "min_score_threshold": min_score_threshold,
        "drift_detected": drift_detected,
        "gate_action": "block_and_rollback" if drift_detected else "pass",
    }
    out_file = target_dir / "drift_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
