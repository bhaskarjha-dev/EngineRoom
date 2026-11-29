"""Tests for workloads, 500-item extraction suite, bootstrap CI gate, roofline, cost, simulator, and evidence."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import jsonschema
from hypothesis import given
from hypothesis import strategies as st

from engineroom.bench.charts import generate_study_charts
from engineroom.bench.cost import compute_serving_cost_and_breakeven
from engineroom.bench.roofline import (
    compute_workload_roofline_points,
    generate_roofline_report,
    measure_local_gpu_roofline,
)
from engineroom.bench.simulator import run_local_simulator
from engineroom.eval.dataset import generate_extraction_suite, load_extraction_cases
from engineroom.eval.gate import run_nightly_drift_check, run_offline_fixture_parity
from engineroom.eval.scorer import (
    evaluate_parity_pair,
    paired_bootstrap_ci,
    score_extraction_case,
)
from engineroom.evidence import generate_evidence_report
from engineroom.platform.drills import run_canary_drill, run_chaos_drill, run_priority_load_step
from engineroom.workloads.generator import generate_trace_corpora


def test_trace_corpora_and_500_item_dataset_validate(tmp_path: Path) -> None:
    manifest = generate_trace_corpora(
        tmp_path / "workloads", citeright_count=12, dutybound_count=12, smoke_count=6
    )
    assert manifest["workloads"]["citeright-rag"] == 12
    assert manifest["workloads"]["dutybound-agent"] == 12
    assert (tmp_path / "workloads" / "guidellm_citeright-rag.jsonl").exists()

    ds_path, card_path = generate_extraction_suite(
        tmp_path / "eval_cases", total_cases=500, core_cases=40
    )
    all_cases = load_extraction_cases(ds_path)
    assert len(all_cases) == 500
    assert len(load_extraction_cases(ds_path, split="dev")) == 150
    assert len(load_extraction_cases(ds_path, split="test")) == 350

    card = json.loads(card_path.read_text(encoding="utf-8"))
    card_schema = json.loads(
        Path("contracts/c2/dataset-card.schema.json").read_text(encoding="utf-8")
    )
    jsonschema.validate(instance=card, schema=card_schema)

    case_schema = json.loads(
        Path("contracts/c2/case-record.schema.json").read_text(encoding="utf-8")
    )
    jsonschema.validate(instance=all_cases[0].model_dump(), schema=case_schema)


def test_scorer_and_paired_bootstrap_gate() -> None:
    target = {
        "doc_id": "RBI-DOR-2026-14",
        "clause_id": "RBI-DOR-2026-14#4.2",
        "effective_date": "2026-04-01",
        "applicable_entities": ["bank", "nbfc"],
        "obligation_summary": "File LCR daily.",
        "severity": "mandatory",
    }
    perfect_score, violations = score_extraction_case(json.dumps(target), target)
    assert perfect_score == 100.0
    assert violations == []

    bad_score, bad_violations = score_extraction_case("not json at all", target)
    assert bad_score == 0.0
    assert bad_violations == ["invalid_json_schema"]

    base = [96.0] * 100
    good_head = [95.0] * 100
    _, ci_low, _ = paired_bootstrap_ci(good_head, base, resamples=2000)
    assert ci_low > -2.0

    bad_head = [90.0] * 100
    _, bad_low, _ = paired_bootstrap_ci(bad_head, base, resamples=2000)
    assert bad_low <= -2.0


@given(
    shift=st.floats(min_value=-10.0, max_value=10.0),
)
def test_paired_bootstrap_shift_invariance(shift: float) -> None:
    base = [80.0 + (i % 5) for i in range(40)]
    head = [v + shift for v in base]
    delta, ci_low, ci_high = paired_bootstrap_ci(head, base, resamples=500)
    assert abs(delta - shift) < 1e-3
    assert ci_low <= delta <= ci_high


def test_offline_parity_cost_roofline_and_simulator_drills(tmp_path: Path) -> None:
    ds_path, _ = generate_extraction_suite(tmp_path / "cases", total_cases=60, core_cases=10)
    parity = run_offline_fixture_parity(dataset_path=ds_path, out_dir=tmp_path / "parity")
    assert parity["comparisons"][0]["decision"] == "pass"

    cases = load_extraction_cases(ds_path, split="test")
    cmp = evaluate_parity_pair(
        arm_name="test-loss",
        model_id="Qwen/Qwen3-4B-AWQ",
        cases=cases,
        head_scores=[80.0] * len(cases),
        base_scores=[95.0] * len(cases),
        resamples=1000,
    )
    assert cmp["decision"] == "loss_reported"

    with run_local_simulator(port=18091) as _sim:
        r = httpx.get("http://127.0.0.1:18091/metrics", timeout=5.0)
        assert "vllm:num_requests_waiting" in r.text
        chat = httpx.post(
            "http://127.0.0.1:18091/v1/chat/completions",
            headers={"X-Inference-Priority": "critical"},
            json={"model": "Qwen/Qwen3-4B", "messages": [{"role": "user", "content": "test"}]},
            timeout=5.0,
        )
        assert chat.status_code == 200

    step = run_priority_load_step(repeats=1, out_dir=tmp_path / "step")
    assert step["slo_preserved"] is True

    canary = run_canary_drill(out_dir=tmp_path / "canary")
    assert canary["valid_adapter_promoted"] is True
    assert canary["bad_adapter_rolled_back"] is True

    chaos = run_chaos_drill(scenario="bad-adapter", repeats=1, out_dir=tmp_path / "chaos")
    assert chaos["all_within_300s"] is True

    drift = run_nightly_drift_check(dataset_path=ds_path, out_dir=tmp_path / "drift")
    assert drift["drift_detected"] is False

    ada_bounds = measure_local_gpu_roofline("rtx-3500-ada-12gb")
    pts = compute_workload_roofline_points(
        [
            {
                "name": "smoke",
                "engine": "vllm",
                "model_id": "Qwen/Qwen3-4B",
                "quantization": "fp8",
                "goodput_tok_s": 120.0,
                "best_p95_ttft_ms": 420.0,
                "best_p95_tpot_ms": 38.0,
                "mean_input_tokens": 900.0,
            }
        ],
        ada_bounds,
    )
    assert len(pts) == 1 and pts[0]["decode_gbps"] > 0

    cost_rep = compute_serving_cost_and_breakeven(
        study_results_root=tmp_path / "no_study",
        out_dir=tmp_path / "cost",
        session_log_path=tmp_path / "session-log.md",
    )
    assert len(cost_rep["breakeven_curve"]) > 0

    # Minimal C8 validation check + dedup latest summary per config name
    (tmp_path / "repo" / "contracts" / "c8").mkdir(parents=True)
    (tmp_path / "repo" / "contracts" / "c8" / "evidence.schema.json").write_text(
        Path("contracts/c8/evidence.schema.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "repo" / "results" / "cost").mkdir(parents=True)
    (tmp_path / "repo" / "results" / "cost" / "cost_report.json").write_text(
        (tmp_path / "cost" / "cost_report.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    for date_tag, gput in [("2026-11-27-a", 10.0), ("2026-11-28-b", 42.5)]:
        sdir = tmp_path / "repo" / "results" / "study" / "smoke" / date_tag
        sdir.mkdir(parents=True)
        (sdir / "study_summary.json").write_text(
            json.dumps(
                {
                    "name": "smoke_vllm_qwen3_0.6b",
                    "engine": "vllm",
                    "mode": "measured",
                    "workload": "smoke",
                    "model_id": "Qwen/Qwen3-0.6B",
                    "quantization": "fp8",
                    "hardware": "Ada 12 GB",
                    "config_path": "bench/configs/smoke_vllm_qwen3_0.6b.yaml",
                    "goodput_tok_s": gput,
                    "best_p95_ttft_ms": 200.0,
                    "best_p95_tpot_ms": 15.0,
                    "best_p95_itl_ms": 12.0,
                    "repeats": 1,
                    "date": "2026-11-28",
                    "commit_sha": "abc",
                }
            ),
            encoding="utf-8",
        )
    ev = generate_evidence_report(repo_root=tmp_path / "repo")
    assert len(ev["rows"]) == 2
    assert any("42.5 tok/s" in r["value"] for r in ev["rows"])

    # Ensure measured parity supersedes lexicographically higher uncommitted-offline directory
    offline_p = tmp_path / "repo" / "results" / "parity" / "2026-11-28-uncommitted-offline"
    measured_p = tmp_path / "repo" / "results" / "parity" / "2026-11-28-b81120f"
    offline_p.mkdir(parents=True)
    measured_p.mkdir(parents=True)
    (offline_p / "parity_summary.json").write_text(
        json.dumps(
            {
                "mode": "offline_fixture",
                "hardware": "Offline",
                "comparisons": [
                    {
                        "arm": "bf16_aa_fixture",
                        "model_id": "offline",
                        "n": 10,
                        "delta_points": 0.0,
                        "ci_low": 0.0,
                        "ci_high": 0.0,
                        "decision": "pass",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (measured_p / "parity_summary.json").write_text(
        json.dumps(
            {
                "mode": "measured",
                "hardware": "RTX 3500 Ada",
                "comparisons": [
                    {
                        "arm": "fp8",
                        "model_id": "Qwen/Qwen3-4B-FP8",
                        "n": 350,
                        "delta_points": 0.0,
                        "ci_low": 0.0,
                        "ci_high": 0.0,
                        "decision": "pass",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ev2 = generate_evidence_report(repo_root=tmp_path / "repo")
    parity_rows = [r for r in ev2["rows"] if r["id"].startswith("parity-")]
    assert len(parity_rows) == 1
    assert parity_rows[0]["id"] == "parity-fp8"
    assert parity_rows[0]["level"] == "V1"


def test_latest_per_name_dedup_and_itl_preference(tmp_path: Path) -> None:
    for stamp, goodput, itl in [("2026-11-27-old", 10.0, 20.0), ("2026-11-28-new", 42.0, 8.0)]:
        d = tmp_path / "results" / "study" / "cfg_a" / stamp
        d.mkdir(parents=True)
        (d / "study_summary.json").write_text(
            json.dumps(
                {
                    "name": "cfg_a",
                    "engine": "vllm",
                    "model_id": "Qwen/Qwen3-4B",
                    "quantization": "fp8",
                    "gpu_profile": "rtx-3500-ada-12gb",
                    "hardware": "Ada",
                    "workload": "citeright-rag",
                    "config_path": "bench/configs/study_vllm_qwen3_4b_fp8_citeright.yaml",
                    "mode": "measured",
                    "repeats": 3,
                    "elapsed_seconds": 60.0,
                    "goodput_tok_s": goodput,
                    "best_p95_ttft_ms": 300.0,
                    "best_p95_tpot_ms": 40.0,
                    "best_p95_itl_ms": itl,
                }
            ),
            encoding="utf-8",
        )
    cost = compute_serving_cost_and_breakeven(
        study_results_root=tmp_path / "results" / "study",
        out_dir=tmp_path / "out_cost",
        session_log_path=tmp_path / "log.md",
    )
    assert len(cost["rows"]) == 1
    assert cost["rows"][0]["goodput_tok_s"] == 42.0

    roof = generate_roofline_report(
        study_results_root=tmp_path / "results" / "study",
        out_dir=tmp_path / "out_roof",
        doc_path=tmp_path / "roof.md",
    )
    assert len(roof["points"]) == 1
    assert roof["points"][0]["goodput_tok_s"] == 42.0
    # Uses pure decode best_p95_itl_ms (8 ms) rather than blended tpot (40 ms)
    assert roof["points"][0]["decode_gbps"] == round((4.2e9 / 0.008) / 1e9, 2)


def test_cluster_evidence_priority_drift_and_quantized_pricing(tmp_path: Path) -> None:
    from engineroom.config import load_price_table

    prices = load_price_table()
    for mid in ("Qwen/Qwen3-4B-FP8", "Qwen/Qwen3-4B-AWQ", "regulatory-extract-v1"):
        usd, inr = prices.compute_cost(mid, 1000, 0, 500)
        assert usd > 0.0 and inr > 0.0

    # Verify sampled_core_traces.json drives V1 sampled_traces drift mode cleanly
    drift_res = run_nightly_drift_check(
        dataset_path=Path("eval/cases/cases_core.jsonl"),
        out_dir=tmp_path / "drift_real",
    )
    assert drift_res["source_mode"] == "sampled_traces"
    assert drift_res["n_sampled"] == 40
    assert drift_res["mean_score"] >= 90.0

    # Verify evidence prefers cluster_kind & sampled_traces over lexicographically higher uncommitted/sim
    repo = tmp_path / "repo"
    (repo / "contracts" / "c8").mkdir(parents=True)
    (repo / "contracts" / "c8" / "evidence.schema.json").write_text(
        Path("contracts/c8/evidence.schema.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    up_dir = repo / "results" / "platform" / "up"
    up_dir.mkdir(parents=True)
    (up_dir / "up_status.json").write_text(
        json.dumps({"mode": "cluster_kind", "ready_pods": 7, "total_pods": 7, "commit_sha": "abc"}),
        encoding="utf-8",
    )
    (up_dir / "audit.json").write_text(json.dumps({"clean": True}), encoding="utf-8")

    for tag, mode in [("2026-11-28-abc", "cluster_kind"), ("2026-11-28-uncommitted", "simulator")]:
        cdir = repo / "results" / "platform" / "canary" / tag
        cdir.mkdir(parents=True)
        (cdir / "canary_results.json").write_text(
            json.dumps(
                {
                    "mode": mode,
                    "commit_sha": "abc",
                    "valid_adapter_promoted": True,
                    "bad_adapter_rolled_back": True,
                    "promoted_detail": {"target_weight": 100, "observed_requests": 25},
                    "rollback_detail": {"target_weight": 0},
                }
            ),
            encoding="utf-8",
        )
    ev = generate_evidence_report(repo_root=repo)
    by_id = {r["id"]: r for r in ev["rows"]}
    assert by_id["platform-kind-cluster"]["level"] == "V1"
    assert by_id["platform-adapter-canary"]["level"] == "V1"

    # Verify optional ncu_kernels.json renders cleanly into roofline markdown and JSON
    ncu_dir = tmp_path / "ncu_roof"
    ncu_dir.mkdir()
    (ncu_dir / "ncu_kernels.json").write_text(
        json.dumps(
            {
                "tool": "NVIDIA Nsight Compute 2025.3.1 (ncu)",
                "kernels": [
                    {
                        "label": "Prefill BF16",
                        "kernel": "ampere_bf16_s1688gemm",
                        "metrics": {
                            "gpu__time_duration.sum": {"value": 1290.0, "unit": "us"},
                            "sm__throughput.avg.pct_of_peak_sustained_elapsed": {
                                "value": 87.87,
                                "unit": "%",
                            },
                            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": {
                                "value": 87.87,
                                "unit": "%",
                            },
                            "dram__throughput.avg.pct_of_peak_sustained_elapsed": {
                                "value": 14.65,
                                "unit": "%",
                            },
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ncu_doc = tmp_path / "ncu_roof.md"
    ncu_rep = generate_roofline_report(
        study_results_root=tmp_path / "results" / "study",
        out_dir=ncu_dir,
        doc_path=ncu_doc,
    )
    assert "ncu_kernels" in ncu_rep
    assert "ampere_bf16_s1688gemm" in ncu_doc.read_text(encoding="utf-8")

    # Verify nsys_timeline.json, ablation GPU hours in cost.py, and SVG chart rendering
    (ncu_dir / "nsys_timeline.json").write_text(
        json.dumps(
            {
                "tool": "NVIDIA Nsight Systems version 2025.3.2",
                "regimes": [
                    {
                        "regime": "decode_b1_eager_36layers",
                        "steps": 20,
                        "total_ms": 413.8,
                        "per_step_ms": 20.69,
                    },
                    {
                        "regime": "decode_b1_cudagraph_36layers",
                        "steps": 20,
                        "total_ms": 367.237,
                        "per_step_ms": 18.362,
                        "speedup_vs_eager": 1.127,
                        "host_overhead_saved_ms_per_step": 2.328,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    nsys_rep = generate_roofline_report(
        study_results_root=tmp_path / "results" / "study",
        out_dir=ncu_dir,
        doc_path=ncu_doc,
    )
    assert "nsys_timeline" in nsys_rep
    assert "decode_b1_cudagraph_36layers" in ncu_doc.read_text(encoding="utf-8")

    std_study_dir = tmp_path / "results" / "study" / "cfg_s" / "2026-11-28-new"
    std_study_dir.mkdir(parents=True)
    (std_study_dir / "study_summary.json").write_text(
        json.dumps(
            {
                "name": "cfg_s",
                "engine": "vllm",
                "model_id": "Qwen/Qwen3-4B",
                "quantization": "fp8",
                "workload": "citeright-rag",
                "mode": "measured",
                "elapsed_seconds": 180.0,
                "goodput_tok_s": 400.0,
                "best_p95_ttft_ms": 220.0,
                "best_p95_tpot_ms": 20.0,
                "best_p95_itl_ms": 18.0,
            }
        ),
        encoding="utf-8",
    )

    abl_study_dir = tmp_path / "results" / "ablations" / "abl_a" / "2026-11-28-new"
    abl_study_dir.mkdir(parents=True)
    (abl_study_dir / "study_summary.json").write_text(
        json.dumps({"mode": "measured", "elapsed_seconds": 360.0}),
        encoding="utf-8",
    )
    (abl_study_dir / "ablation_summary.json").write_text(
        json.dumps(
            {
                "ablation_name": "ablation_prefix_caching_off",
                "mode": "measured",
                "goodput_delta_tok_s": -12.5,
                "ttft_p95_delta_ms": 40.0,
            }
        ),
        encoding="utf-8",
    )
    cost_with_abl = compute_serving_cost_and_breakeven(
        study_results_root=tmp_path / "results" / "study",
        out_dir=tmp_path / "out_cost2",
        session_log_path=tmp_path / "log2.md",
    )
    assert cost_with_abl["spend_ledger"]["local_study_gpu_hours"] == 0.05
    assert cost_with_abl["spend_ledger"]["local_ablation_gpu_hours"] == 0.1
    assert cost_with_abl["spend_ledger"]["local_ada_gpu_hours"] == 0.15

    charts = generate_study_charts(
        roofline_path=ncu_dir / "roofline.json",
        cost_path=tmp_path / "out_cost2" / "cost_report.json",
        ablations_root=tmp_path / "results" / "ablations",
        out_dir=tmp_path / "figures",
    )
    assert set(charts.keys()) == {"roofline", "goodput", "breakeven"}
    for chart_path in charts.values():
        svg_text = chart_path.read_text(encoding="utf-8")
        assert "<svg" in svg_text and "</svg>" in svg_text
