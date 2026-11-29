"""Unit economics ($/M tokens at p95 SLO), hosted break-even curves, and GPU spend ledger."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engineroom.config import load_price_table


def _sum_measured_elapsed_hours(root: Path) -> float:
    """Sum measured GPU elapsed hours across study_summary.json files under root."""
    if not root.exists():
        return 0.0
    total = 0.0
    for path in sorted(root.rglob("study_summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("mode") == "simulator":
            continue
        total += float(summary.get("elapsed_seconds", 0.0) or 0.0) / 3600.0
    return total


def compute_serving_cost_and_breakeven(
    *,
    study_results_root: Path = Path("results/study"),
    ablation_results_root: Path | None = None,
    out_dir: Path = Path("results/cost"),
    session_log_path: Path = Path("docs/ops/session-log.md"),
) -> dict[str, Any]:
    """Derive $/M tokens at goodput and hosted API break-even volumes from committed prices.yaml."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ablation_root = (
        ablation_results_root
        if ablation_results_root is not None
        else study_results_root.parent / "ablations"
    )
    prices = load_price_table()
    usd_to_inr = prices.usd_to_inr
    hosted_ref = prices.hosted_apis["qwen3-4b-hosted"]
    # Blended hosted open-model API rate assuming 4:1 input:output ratio from trace corpus
    blended_hosted_usd_per_1m_out = hosted_ref.output_per_1m_usd + (
        4.0 * hosted_ref.input_per_1m_usd
    )

    rows: list[dict[str, Any]] = []
    study_gpu_hours = _sum_measured_elapsed_hours(study_results_root)
    ablation_gpu_hours = _sum_measured_elapsed_hours(ablation_root)
    total_local_gpu_hours = study_gpu_hours + ablation_gpu_hours
    if study_results_root.exists():
        latest_summaries: dict[str, tuple[Path, dict[str, Any]]] = {}
        for p in sorted(study_results_root.rglob("study_summary.json")):
            summary = json.loads(p.read_text(encoding="utf-8"))
            if summary.get("mode") == "simulator":
                continue
            latest_summaries[str(summary.get("name", p.stem))] = (p, summary)
        for _name, (p, summary) in sorted(latest_summaries.items()):
            gpu_profile = str(summary.get("gpu_profile", "rtx-3500-ada-12gb"))
            rate_cfg = prices.gpu_hourly_rates[gpu_profile]
            hourly_usd = rate_cfg.effective_usd_per_hour
            goodput_tok_s = float(summary.get("goodput_tok_s", 0.0) or 0.0)

            tokens_per_hour = goodput_tok_s * 3600.0
            if tokens_per_hour > 0:
                usd_per_1m_output = round((hourly_usd / tokens_per_hour) * 1_000_000.0, 4)
                inr_per_1m_output = round(usd_per_1m_output * usd_to_inr, 2)
                # Break-even monthly output tokens (M tok/mo) assuming 730 h/mo dedicated instance
                monthly_instance_usd = hourly_usd * 730.0
                breakeven_m_out_tok_per_mo = round(
                    monthly_instance_usd / blended_hosted_usd_per_1m_out, 2
                )
            else:
                usd_per_1m_output = 0.0
                inr_per_1m_output = 0.0
                breakeven_m_out_tok_per_mo = 0.0

            rows.append(
                {
                    "name": summary.get("name"),
                    "engine": summary.get("engine"),
                    "model_id": summary.get("model_id"),
                    "quantization": summary.get("quantization"),
                    "workload": summary.get("workload"),
                    "gpu_profile": gpu_profile,
                    "goodput_tok_s": goodput_tok_s,
                    "hourly_usd": hourly_usd,
                    "usd_per_1m_output_tokens": usd_per_1m_output,
                    "inr_per_1m_output_tokens": inr_per_1m_output,
                    "hosted_ref_usd_per_1m_blended": round(blended_hosted_usd_per_1m_out, 4),
                    "breakeven_m_output_tokens_per_month": breakeven_m_out_tok_per_mo,
                    "results_path": p.as_posix(),
                }
            )

    # Generate break-even volume sweep curve (10M .. 5000M output tokens/month)
    l4_hourly = prices.gpu_hourly_rates["l4-24gb-rented-confirm"].effective_usd_per_hour
    ada_hourly = prices.gpu_hourly_rates["rtx-3500-ada-12gb"].effective_usd_per_hour
    curve: list[dict[str, float]] = []
    for m_tok in (10, 50, 100, 250, 500, 1000, 2000, 5000):
        hosted_mo_usd = round(m_tok * blended_hosted_usd_per_1m_out, 2)
        ada_mo_usd = round(ada_hourly * 730.0, 2)
        l4_mo_usd = round(l4_hourly * 730.0, 2)
        curve.append(
            {
                "monthly_output_tokens_m": float(m_tok),
                "hosted_api_monthly_usd": hosted_mo_usd,
                "self_hosted_ada_monthly_usd": ada_mo_usd,
                "self_hosted_l4_monthly_usd": l4_mo_usd,
            }
        )

    report = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "price_table_date": prices.effective_date,
        "usd_to_inr": usd_to_inr,
        "hosted_reference_model": hosted_ref.model,
        "hosted_blended_usd_per_1m_output": round(blended_hosted_usd_per_1m_out, 4),
        "rows": rows,
        "breakeven_curve": curve,
        "spend_ledger": {
            "local_ada_gpu_hours": round(total_local_gpu_hours, 4),
            "local_study_gpu_hours": round(study_gpu_hours, 4),
            "local_ablation_gpu_hours": round(ablation_gpu_hours, 4),
            "local_cloud_spend_inr": 0.0,
            "l4_1h_confirm_budget_cap_inr": 200.0,
            "l4_1h_confirm_spend_inr": 0.0,
            "gke_trial_spend_inr": 0.0,
        },
    }
    (out_dir / "cost_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    session_log_path.parent.mkdir(parents=True, exist_ok=True)
    log_lines = [
        "# GPU Hours and Spend Session Log",
        "",
        f"- **Updated:** {report['generated_at']}",
        f"- **Price Table Date:** {prices.effective_date} (1 USD = {usd_to_inr:.2f} INR)",
        "",
        "| Environment | Hardware | GPU-Hours Logged | Actual Cloud Spend (INR) | Notes |",
        "|---|---|---:|---:|---|",
        f"| Local WSL2 Workstation | NVIDIA RTX 3500 Ada 12 GB | {total_local_gpu_hours:.3f} | 0.00 | Primary sweeps, ablations, quantization, parity |",
        "| Rented 1h Confirm | NVIDIA L4 24 GB | 0.000 | 0.00 | Pending human-authorized 1h run (budget cap <= 200 INR) |",
        "| GCP Free Trial GKE | GKE L4 (g2-standard-4) | 0.000 | 0.00 | Pending personal GCP trial session + make audit |",
    ]
    session_log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return report
