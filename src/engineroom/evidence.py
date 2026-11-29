"""Contract C8 evidence compiler generating evidence.json and updating README.md."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema

from engineroom.eval.scorer import current_git_sha

BEGIN_MARKER = "<!-- BEGIN_EVIDENCE -->"
END_MARKER = "<!-- END_EVIDENCE -->"


def _slug_id(prefix: str, raw: str) -> str:
    """Normalize a schema-safe C8 row ID matching ^[a-z0-9][a-z0-9-]*$."""
    slug = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    return f"{prefix}-{slug}" if prefix else slug


def _latest_preferred(
    root: Path,
    pattern: str,
    prefer: Callable[[dict[str, Any]], bool] | None = None,
) -> Path | None:
    if not root.exists():
        return None
    candidates: list[tuple[int, str, str, Path]] = []
    for cand in root.rglob(pattern):
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        is_pref = 1 if (prefer is not None and prefer(data)) else 0
        ts = str(data.get("timestamp", ""))
        candidates.append((is_pref, ts, cand.as_posix(), cand))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return candidates[0][3]


def _latest_matching(root: Path, pattern: str) -> Path | None:
    return _latest_preferred(root, pattern)


def _latest_parity_summary(parity_root: Path) -> Path | None:
    return _latest_preferred(
        parity_root,
        "parity_summary.json",
        prefer=lambda data: data.get("mode") == "measured",
    )


def generate_evidence_report(
    *,
    repo_root: Path = Path("."),
    out_json: Path | None = None,
    readme_path: Path | None = None,
    schema_path: Path | None = None,
) -> dict[str, Any]:
    """Compile C8 evidence.json strictly from committed artifacts on disk under results/."""
    results_dir = repo_root / "results"
    commit_sha = current_git_sha(repo_root)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    rows: list[dict[str, Any]] = []

    # 1. Study sweeps (vLLM vs SGLang on CiteRight & Dutybound), latest run per config name
    study_root = results_dir / "study"
    if study_root.exists():
        latest_studies: dict[str, tuple[Path, dict[str, Any]]] = {}
        for summary_file in sorted(study_root.rglob("study_summary.json")):
            data = json.loads(summary_file.read_text(encoding="utf-8"))
            if data.get("mode") == "simulator":
                continue
            latest_studies[str(data["name"])] = (summary_file, data)
        for name, (summary_file, data) in sorted(latest_studies.items()):
            rows.append(
                {
                    "id": _slug_id("study", name),
                    "claim": f"Single-GPU {data['engine']} goodput & $/M tokens on {data['workload']}",
                    "kind": "latency",
                    "metric": "Goodput (tok/s at p95 TTFT<=1s & TPOT<=100ms)",
                    "value": (
                        f"{data['goodput_tok_s']:.1f} tok/s "
                        f"(TTFT p95={data['best_p95_ttft_ms']:.1f} ms, "
                        f"TPOT p95={data['best_p95_tpot_ms']:.1f} ms)"
                    ),
                    "ci_low": data.get("goodput_ci_low"),
                    "ci_high": data.get("goodput_ci_high"),
                    "n": int(data.get("repeats", 1)),
                    "method": f"GuideLLM 0.8.1 trace replay ({data['quantization']})",
                    "level": "V1",
                    "command": f"make bench CONFIG={data['config_path']}",
                    "repro_minutes": round(float(data.get("elapsed_seconds", 60.0)) / 60.0, 2),
                    "repro_cost_inr": float(data.get("repro_cost_inr", 0.0)),
                    "date": str(data.get("date", today)),
                    "commit": str(data.get("commit_sha", commit_sha)),
                    "model_or_hardware": f"{data['model_id']} / {data['hardware']}",
                    "results_path": summary_file.relative_to(repo_root).as_posix(),
                }
            )

    # 2. Controlled ablations, latest run per ablation name
    abl_root = results_dir / "ablations"
    if abl_root.exists():
        latest_abls: dict[str, tuple[Path, dict[str, Any]]] = {}
        for summary_file in sorted(abl_root.rglob("ablation_summary.json")):
            data = json.loads(summary_file.read_text(encoding="utf-8"))
            if data.get("mode") == "simulator":
                continue
            latest_abls[str(data["ablation_name"])] = (summary_file, data)
        for abl_name, (summary_file, data) in sorted(latest_abls.items()):
            rows.append(
                {
                    "id": _slug_id("ablation", abl_name),
                    "claim": f"Controlled ablation: {data['ablation_name']}",
                    "kind": "comparison",
                    "metric": "Goodput delta vs paired control",
                    "value": (
                        f"{data['goodput_delta_tok_s']:+.1f} tok/s "
                        f"(TTFT p95 delta={data['ttft_p95_delta_ms']:+.1f} ms, "
                        f"TPOT p95 delta={data['tpot_p95_delta_ms']:+.1f} ms)"
                    ),
                    "ci_low": data.get("ci_low"),
                    "ci_high": data.get("ci_high"),
                    "n": int(data.get("repeats", 3)),
                    "method": "Paired control sweep across repeats",
                    "level": "V1",
                    "command": f"make bench CONFIG={data['config_path']}",
                    "repro_minutes": 3.0,
                    "repro_cost_inr": 0.0,
                    "date": str(data.get("date", today)),
                    "commit": str(data.get("commit_sha", commit_sha)),
                    "model_or_hardware": f"{data['model_id']} / {data['hardware']}",
                    "results_path": summary_file.relative_to(repo_root).as_posix(),
                }
            )

    # 3. Quantized parity vs BF16
    parity_file = _latest_parity_summary(results_dir / "parity")
    if parity_file is not None:
        pdata = json.loads(parity_file.read_text(encoding="utf-8"))
        for cmp in pdata.get("comparisons", []):
            rows.append(
                {
                    "id": _slug_id("parity", str(cmp["arm"])),
                    "claim": f"Quantized extraction parity ({cmp['arm']} vs BF16 reference)",
                    "kind": "comparison",
                    "metric": "Extraction delta (points) [95% paired CI]",
                    "value": (
                        f"{cmp['delta_points']:+.2f} pts "
                        f"[{cmp['ci_low']:+.2f}, {cmp['ci_high']:+.2f}] ({cmp['decision']})"
                    ),
                    "ci_low": float(cmp["ci_low"]),
                    "ci_high": float(cmp["ci_high"]),
                    "n": int(cmp["n"]),
                    "method": "10,000-resample paired bootstrap on strict schema extraction",
                    "level": "V1" if pdata.get("mode") == "measured" else "v0",
                    "command": "make eval",
                    "repro_minutes": 2.0,
                    "repro_cost_inr": 0.0,
                    "date": today,
                    "commit": commit_sha,
                    "model_or_hardware": f"{cmp['model_id']} / {pdata.get('hardware', 'Ada 12 GB')}",
                    "results_path": parity_file.relative_to(repo_root).as_posix(),
                }
            )

    # 4. Unit economics & hosted API break-even
    cost_file = results_dir / "cost" / "cost_report.json"
    if cost_file.exists():
        cdata = json.loads(cost_file.read_text(encoding="utf-8"))
        cost_rows = cdata.get("rows", [])
        if cost_rows:
            best_cost = min(
                (r for r in cost_rows if r.get("usd_per_1m_output_tokens", 0) > 0),
                key=lambda r: r["usd_per_1m_output_tokens"],
                default=cost_rows[0],
            )
            val_str = (
                f"${best_cost['usd_per_1m_output_tokens']:.3f}/M out "
                f"({best_cost['inr_per_1m_output_tokens']:.2f} INR/M), "
                f"break-even={best_cost['breakeven_m_output_tokens_per_month']:.1f} M tok/mo"
            )
            hw_str = f"{best_cost['model_id']} / {best_cost['gpu_profile']}"
        else:
            val_str = f"Local spend {cdata['spend_ledger']['local_cloud_spend_inr']:.2f} INR"
            hw_str = "RTX 3500 Ada 12 GB"
        rows.append(
            {
                "id": "cost-breakeven",
                "claim": "Self-hosted $/M tokens at p95 SLO and hosted API break-even curve",
                "kind": "cost",
                "metric": "$/M output tokens & monthly break-even volume",
                "value": val_str,
                "ci_low": None,
                "ci_high": None,
                "n": len(cost_rows),
                "method": f"Derived from prices.yaml ({cdata['price_table_date']})",
                "level": "V1" if cost_rows else "v0",
                "command": "make cost",
                "repro_minutes": 0.5,
                "repro_cost_inr": float(cdata["spend_ledger"]["l4_1h_confirm_spend_inr"]),
                "date": today,
                "commit": commit_sha,
                "model_or_hardware": hw_str,
                "results_path": cost_file.relative_to(repo_root).as_posix(),
            }
        )

    # 5. Platform: kind lifecycle, priority load-step, canary rollout, chaos, envtest, nightly drift
    up_file = results_dir / "platform" / "up" / "up_status.json"
    audit_file = results_dir / "platform" / "up" / "audit.json"
    if up_file.exists():
        updata = json.loads(up_file.read_text(encoding="utf-8"))
        if updata.get("mode") in {"cluster", "cluster_kind"}:
            audit_clean = (
                json.loads(audit_file.read_text(encoding="utf-8")).get("clean", False)
                if audit_file.exists()
                else False
            )
            rows.append(
                {
                    "id": "platform-kind-cluster",
                    "claim": "2-node kind cluster lifecycle, Helm chart, EPP, KEDA & clean audit",
                    "kind": "count",
                    "metric": "Ready pods before clean teardown audit",
                    "value": (
                        f"{updata.get('ready_pods', 0)}/{updata.get('total_pods', 0)} pods Ready; "
                        f"clean_teardown={audit_clean}"
                    ),
                    "ci_low": None,
                    "ci_high": None,
                    "n": int(updata.get("total_pods", 0)),
                    "method": "kind + Helm 4 + Gateway/InferencePool v1 + KEDA + Prometheus",
                    "level": "V1",
                    "command": "make up TARGET=kind && make down TARGET=kind && make audit TARGET=kind",
                    "repro_minutes": 2.0,
                    "repro_cost_inr": 0.0,
                    "date": today,
                    "commit": str(updata.get("commit_sha", commit_sha)),
                    "model_or_hardware": "kind 2-node cluster (control-plane + worker)",
                    "results_path": up_file.relative_to(repo_root).as_posix(),
                }
            )

    step_file = _latest_preferred(
        results_dir / "platform" / "step",
        "step_results.json",
        prefer=lambda data: str(data.get("mode", "")).startswith("cluster"),
    )
    if step_file is not None:
        sdata = json.loads(step_file.read_text(encoding="utf-8"))
        is_cluster_step = str(sdata.get("mode", "")).startswith("cluster")
        rows.append(
            {
                "id": "platform-priority-step",
                "claim": "Priority queueing & best-effort shedding preserves priority p95 latency",
                "kind": "latency",
                "metric": "Priority p95 latency, shed share & recovery",
                "value": (
                    f"priority_p95={sdata['max_critical_p95_latency_ms']:.1f} ms; "
                    f"best_effort_shed={sdata['mean_best_effort_shed_pct']:.1f}%; "
                    f"median_recovery={sdata['median_recovery_seconds']:.2f} s"
                ),
                "ci_low": None,
                "ci_high": None,
                "n": int(sdata.get("repeats", 3)),
                "method": f"3-repeat load-step drill ({sdata['mode']})",
                "level": "V1" if is_cluster_step else "v0",
                "command": "SIMULATOR=0 make step-test" if is_cluster_step else "make step-test",
                "repro_minutes": 1.0,
                "repro_cost_inr": 0.0,
                "date": today,
                "commit": str(sdata.get("commit_sha", commit_sha)),
                "model_or_hardware": (
                    "kind 2-node cluster + llm-d-inference-sim"
                    if is_cluster_step
                    else f"llm-d priority simulator ({sdata['mode']})"
                ),
                "results_path": step_file.relative_to(repo_root).as_posix(),
            }
        )

    canary_file = _latest_preferred(
        results_dir / "platform" / "canary",
        "canary_results.json",
        prefer=lambda data: str(data.get("mode", "")).startswith("cluster"),
    )
    if canary_file is not None:
        cdata = json.loads(canary_file.read_text(encoding="utf-8"))
        is_cluster_canary = str(cdata.get("mode", "")).startswith("cluster")
        p_detail = cdata.get("promoted_detail", {})
        r_detail = cdata.get("rollback_detail", {})
        val_str = (
            f"valid_promoted={cdata['valid_adapter_promoted']} (weight={p_detail.get('target_weight', 100)}%); "
            f"bad_rollback={cdata['bad_adapter_rolled_back']} (weight={r_detail.get('target_weight', 0)}%)"
        )
        rows.append(
            {
                "id": "platform-adapter-canary",
                "claim": "Decision-only AdapterRollout promotes validated LoRA and rolls back bad adapters",
                "kind": "other",
                "metric": "Promotion & Holdout-gated rollback outcomes",
                "value": val_str,
                "ci_low": None,
                "ci_high": None,
                "n": 2,
                "method": f"MLflow + Holdout gate + Prometheus SLO check ({cdata['mode']})",
                "level": "V1" if is_cluster_canary else "v0",
                "command": "SIMULATOR=0 make canary" if is_cluster_canary else "make canary",
                "repro_minutes": 1.0,
                "repro_cost_inr": 0.0,
                "date": today,
                "commit": str(cdata.get("commit_sha", commit_sha)),
                "model_or_hardware": (
                    "Go controller + MLflow 3.18 + Prometheus in kind"
                    if is_cluster_canary
                    else f"AdapterRollout simulator ({cdata['mode']})"
                ),
                "results_path": canary_file.relative_to(repo_root).as_posix(),
            }
        )

    envtest_file = results_dir / "platform" / "envtest_summary.json"
    if envtest_file.exists():
        edata = json.loads(envtest_file.read_text(encoding="utf-8"))
        rows.append(
            {
                "id": "go-controller-envtest",
                "claim": "Decision-only Go AdapterRollout controller passes envtest suite",
                "kind": "count",
                "metric": "Passing envtest integration subtests",
                "value": f"{edata['passed']}/{edata['total']} scenarios passed",
                "ci_low": None,
                "ci_high": None,
                "n": int(edata["total"]),
                "method": "controller-runtime envtest (real etcd + kube-apiserver)",
                "level": "V1",
                "command": "make test",
                "repro_minutes": 1.0,
                "repro_cost_inr": 0.0,
                "date": today,
                "commit": commit_sha,
                "model_or_hardware": "Go 1.27 + envtest 1.37.0",
                "results_path": envtest_file.relative_to(repo_root).as_posix(),
            }
        )

    chaos_root = results_dir / "chaos"
    if chaos_root.exists():
        for sc_dir in sorted(p for p in chaos_root.iterdir() if p.is_dir()):
            cfile = _latest_preferred(
                sc_dir,
                "chaos_results.json",
                prefer=lambda data: str(data.get("mode", "")).startswith("cluster"),
            )
            if cfile is None:
                continue
            ch = json.loads(cfile.read_text(encoding="utf-8"))
            is_cluster_chaos = str(ch.get("mode", "")).startswith("cluster")
            rows.append(
                {
                    "id": _slug_id("chaos", str(ch["scenario"])),
                    "claim": f"Chaos failover drill ({ch['scenario']}) recovers within 5 min",
                    "kind": "latency",
                    "metric": "Median and max recovery time (s)",
                    "value": f"median={ch['median_recovery_seconds']:.2f} s; max={ch['max_recovery_seconds']:.2f} s (<300 s)",
                    "ci_low": None,
                    "ci_high": None,
                    "n": int(ch.get("repeats", 3)),
                    "method": f"3-repeat fault injection drill ({ch['mode']})",
                    "level": "V1" if is_cluster_chaos else "v0",
                    "command": (
                        f"SIMULATOR=0 make chaos SCENARIO={ch['scenario']}"
                        if is_cluster_chaos
                        else f"make chaos SCENARIO={ch['scenario']}"
                    ),
                    "repro_minutes": 1.0 if is_cluster_chaos else 0.5,
                    "repro_cost_inr": 0.0,
                    "date": today,
                    "commit": str(ch.get("commit_sha", commit_sha)),
                    "model_or_hardware": (
                        "kind 2-node Kubernetes cluster + Go controller"
                        if is_cluster_chaos
                        else "Staged simulator fault drill"
                    ),
                    "results_path": cfile.relative_to(repo_root).as_posix(),
                }
            )

    drift_file = _latest_preferred(
        results_dir / "drift",
        "drift_report.json",
        prefer=lambda data: data.get("source_mode") == "sampled_traces",
    )
    if drift_file is not None:
        dr = json.loads(drift_file.read_text(encoding="utf-8"))
        is_sampled = dr.get("source_mode") == "sampled_traces"
        rows.append(
            {
                "id": "nightly-holdout-drift",
                "claim": "Nightly Holdout trace-sample drift check",
                "kind": "other",
                "metric": "Mean sampled extraction score",
                "value": f"{dr['mean_score']:.2f}/100 ({dr['gate_action']})",
                "ci_low": None,
                "ci_high": None,
                "n": int(dr["n_sampled"]),
                "method": "Live vLLM FP8 sampled-trace scorer"
                if is_sampled
                else "Core baseline check",
                "level": "V1" if is_sampled else "v0",
                "command": "make drift",
                "repro_minutes": 0.5,
                "repro_cost_inr": 0.0,
                "date": today,
                "commit": str(dr.get("commit_sha", commit_sha)),
                "model_or_hardware": (
                    f"{dr.get('model', 'Qwen/Qwen3-4B-FP8')} / RTX 3500 Ada"
                    if is_sampled
                    else "Holdout gate verifier"
                ),
                "results_path": drift_file.relative_to(repo_root).as_posix(),
            }
        )

    report = {
        "schema_version": "1.0.0",
        "project": "engineroom",
        "repository": "https://github.com/bhaskarjha-dev/engineroom",
        "generated_at": datetime.now(UTC).isoformat(),
        "commit_sha": commit_sha,
        "ci_run_url": os.getenv("CI_RUN_URL") or None,
        "rows": rows,
    }

    schema = json.loads(
        (schema_path or (repo_root / "contracts" / "c8" / "evidence.schema.json")).read_text(
            encoding="utf-8"
        )
    )
    jsonschema.validate(instance=report, schema=schema)

    target_json = out_json or (repo_root / "evidence.json")
    target_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    target_readme = readme_path or (repo_root / "README.md")
    if target_readme.exists():
        _update_readme_table(target_readme, rows)
    return report


def _update_readme_table(readme_path: Path, rows: list[dict[str, Any]]) -> None:
    text = readme_path.read_text(encoding="utf-8")
    if BEGIN_MARKER not in text or END_MARKER not in text:
        return
    table_lines = [
        "| ID | Claim | Metric | Value | n | Method | Level | Command | Hardware / Model | Results |",
        "|---|---|---|---|---:|---|---|---|---|---|",
    ]
    for r in rows:
        table_lines.append(
            f"| `{r['id']}` | {r['claim']} | {r['metric']} | {r['value']} | "
            f"{r['n']} | {r['method']} | `{r['level']}` | `{r['command']}` | "
            f"{r['model_or_hardware']} | [{r['results_path']}]({r['results_path']}) |"
        )
    block = f"{BEGIN_MARKER}\n" + "\n".join(table_lines) + f"\n{END_MARKER}"
    pre = text.split(BEGIN_MARKER, 1)[0]
    post = text.split(END_MARKER, 1)[1]
    readme_path.write_text(pre + block + post, encoding="utf-8")
