"""Strict schema-validated extraction grader and 10,000-resample paired bootstrap CI gate."""

from __future__ import annotations

import hashlib
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from engineroom.eval.dataset import ExtractionCase


class StrictExtractionOutput(BaseModel):
    """Schema enforced under constrained decoding and extraction scoring."""

    doc_id: str = Field(min_length=3)
    clause_id: str = Field(min_length=5)
    effective_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    applicable_entities: list[str] = Field(min_length=1)
    obligation_summary: str = Field(min_length=5)
    severity: Literal["mandatory", "advisory", "reporting"]


def score_extraction_case(raw_response: str, target: dict[str, Any]) -> tuple[float, list[str]]:
    """Score one model output on [0.0, 100.0] against target regulatory extraction ground truth."""
    cleaned = raw_response.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = StrictExtractionOutput.model_validate_json(cleaned)
    except (ValidationError, ValueError):
        return 0.0, ["invalid_json_schema"]

    violations: list[str] = []
    score = 0.0
    if parsed.doc_id.strip() == str(target["doc_id"]).strip():
        score += 25.0
    else:
        violations.append("wrong_doc_id")

    if parsed.clause_id.strip() == str(target["clause_id"]).strip():
        score += 25.0
    else:
        violations.append("wrong_clause_id")

    if parsed.effective_date.strip() == str(target["effective_date"]).strip():
        score += 15.0
    else:
        violations.append("wrong_effective_date")

    if parsed.severity == target["severity"]:
        score += 15.0
    else:
        violations.append("wrong_severity")

    pred_ent = {e.strip().lower() for e in parsed.applicable_entities if e.strip()}
    gold_ent = {str(e).strip().lower() for e in target.get("applicable_entities", [])}
    union = pred_ent | gold_ent
    jaccard = (len(pred_ent & gold_ent) / len(union)) if union else 1.0
    score += 20.0 * jaccard
    if jaccard < 1.0:
        violations.append("entity_set_mismatch")

    return round(score, 4), violations


def paired_bootstrap_ci(
    head_scores: list[float],
    base_scores: list[float],
    *,
    resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute (mean_delta, ci_low, ci_high) via paired percentile bootstrap."""
    if len(head_scores) != len(base_scores) or not head_scores:
        raise ValueError("head_scores and base_scores must be non-empty and equal length")
    diffs = np.asarray(head_scores, dtype=np.float64) - np.asarray(base_scores, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = diffs.shape[0]
    idx = rng.integers(0, n, size=(resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    mean_delta = float(diffs.mean())
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return round(mean_delta, 4), round(ci_low, 4), round(ci_high, 4)


def paired_sign_flip_pvalue(
    head_scores: list[float],
    base_scores: list[float],
    *,
    resamples: int = 4_000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip randomization p-value."""
    diffs = np.asarray(head_scores, dtype=np.float64) - np.asarray(base_scores, dtype=np.float64)
    obs = abs(float(diffs.mean()))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(resamples, diffs.shape[0]))
    null_means = np.abs((signs * diffs).mean(axis=1))
    p = float((np.sum(null_means >= obs) + 1) / (resamples + 1))
    return round(min(1.0, p), 6)


def cohens_dz_and_mde(head_scores: list[float], base_scores: list[float]) -> tuple[float, float]:
    """Compute paired Cohen's dz and analytical 80%-power MDE in points."""
    diffs = np.asarray(head_scores, dtype=np.float64) - np.asarray(base_scores, dtype=np.float64)
    sd = float(diffs.std(ddof=1)) if diffs.shape[0] > 1 else 0.0
    dz = float(diffs.mean() / sd) if sd > 1e-9 else 0.0
    # One-sided/two-sided normal approximation (z_alpha=1.96 + z_beta=0.84 = 2.80)
    mde = (2.80 * sd) / math.sqrt(max(1, diffs.shape[0]))
    return round(dz, 4), round(mde, 4)


def evaluate_parity_pair(
    *,
    arm_name: str,
    model_id: str,
    cases: list[ExtractionCase],
    head_scores: list[float],
    base_scores: list[float],
    min_ci_low_points: float = -2.0,
    resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate paired parity gate (95% CI lower bound > -2.0 points vs BF16)."""
    mean_delta, ci_low, ci_high = paired_bootstrap_ci(
        head_scores, base_scores, resamples=resamples, seed=seed
    )
    p_val = paired_sign_flip_pvalue(head_scores, base_scores, seed=seed)
    dz, mde = cohens_dz_and_mde(head_scores, base_scores)
    passed = ci_low > min_ci_low_points
    return {
        "arm": arm_name,
        "model_id": model_id,
        "n": len(cases),
        "base_mean": round(float(np.mean(base_scores)), 4),
        "head_mean": round(float(np.mean(head_scores)), 4),
        "delta_points": mean_delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_method": "paired_percentile_bootstrap",
        "resamples": resamples,
        "p_value": p_val,
        "cohens_dz": dz,
        "mde_80_points": mde,
        "threshold_ci_low_gt": min_ci_low_points,
        "decision": "pass" if passed else "loss_reported",
    }


def current_git_sha(repo_root: Path = Path(".")) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else "uncommitted"


def build_c2_run_results(
    *,
    suite: str,
    dataset_path: Path,
    model_id: str,
    arm_name: str,
    scores: list[float],
    comparisons: list[dict[str, Any]],
    commit_sha: str,
    hardware: str,
    resamples: int = 10_000,
) -> dict[str, Any]:
    """Build Contract C2-compliant results.json payload for an evaluation run."""
    arr = np.asarray(scores, dtype=np.float64)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(arr), size=(resamples, len(arr)))
    boot = arr[idx].mean(axis=1)
    mean_val = round(float(arr.mean()), 4)
    ci_low = round(float(np.quantile(boot, 0.025)), 4)
    ci_high = round(float(np.quantile(boot, 0.975)), 4)

    c2_comparisons = []
    for cmp in comparisons:
        c2_comparisons.append(
            {
                "base_commit": commit_sha,
                "metric": "extraction_schema_score",
                "base_value": cmp["base_mean"],
                "head_value": cmp["head_mean"],
                "delta": cmp["delta_points"],
                "paired_ci_low": cmp["ci_low"],
                "paired_ci_high": cmp["ci_high"],
                "effect_size_points": cmp["delta_points"],
                "cohens_dz": cmp["cohens_dz"],
                "test_name": "paired_bootstrap_10k_and_sign_flip",
                "p_value": cmp["p_value"],
                "holm_alpha": 0.05,
                "mde_80": cmp["mde_80_points"],
                "decision": "pass" if cmp["decision"] == "pass" else "warn",
                "reason": (
                    f"{cmp['arm']} vs BF16 CI=[{cmp['ci_low']:.2f}, {cmp['ci_high']:.2f}] "
                    f"(threshold > {cmp['threshold_ci_low_gt']:.1f} pts)"
                ),
            }
        )

    return {
        "schema_version": "1.0.0",
        "suite": suite,
        "suite_kind": "offline",
        "dataset_version": "1.0.0",
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "commit_sha": commit_sha,
        "timestamp": datetime.now(UTC).isoformat(),
        "inspect_version": "0.3.280",
        "holdout_version": "0.1.0",
        "model_aliases": {arm_name: model_id},
        "price_table_date": "2026-11-28",
        "environment": {"hardware": hardware},
        "metrics": [
            {
                "name": "extraction_schema_score",
                "role": "gated",
                "value": mean_val,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "ci_method": "percentile_bootstrap",
                "resamples": resamples,
                "n": len(scores),
                "seeds": [42],
                "epochs": 1,
                "is_judged": False,
            }
        ],
        "comparisons": c2_comparisons,
    }
