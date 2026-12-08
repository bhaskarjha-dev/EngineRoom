"""Contract verification suite for C1, C2, C5, C6, C7, and C8 schemas and artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path

import jsonschema
import yaml


def test_embedded_contract_schemas_are_valid_draft_2020_12() -> None:
    schema_paths = [
        Path("contracts/c1/manifest.schema.json"),
        Path("contracts/c2/case-record.schema.json"),
        Path("contracts/c2/dataset-card.schema.json"),
        Path("contracts/c2/run-results.schema.json"),
        Path("contracts/c2/sample-result.schema.json"),
        Path("contracts/c8/evidence.schema.json"),
    ]
    for path in schema_paths:
        assert path.exists(), f"Missing embedded contract schema: {path}"
        schema = json.loads(path.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)


def test_c5_c6_c7_contract_files_present_and_clean() -> None:
    c5 = Path("contracts/c5-router-config.yaml").read_text(encoding="utf-8")
    assert "engineroom" in c5
    forbidden_proxy = "lite" + "llm"
    assert forbidden_proxy not in c5.lower()

    c6 = json.loads(Path("contracts/c6/sample_trace.json").read_text(encoding="utf-8"))
    attrs = c6[0]["attributes"]
    for req_attr in (
        "gen_ai.operation.name",
        "gen_ai.provider.name",
        "gen_ai.request.model",
        "gen_ai.response.model",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "app.cost_usd",
        "app.cost_inr",
        "app.tenant",
        "app.run_id",
        "app.eval.case_id",
    ):
        assert req_attr in attrs

    c7 = Path("contracts/c7/deploy.md").read_text(encoding="utf-8")
    assert "/healthz" in c7 and "/readyz" in c7

    dockerfile = Path("controller/Dockerfile").read_text(encoding="utf-8")
    assert "USER 65532:65532" in dockerfile


def test_platform_dashboards_slos_figures_and_evidence_consistency() -> None:
    serving_dash = json.loads(
        Path("deploy/dashboards/serving-slo.json").read_text(encoding="utf-8")
    )
    lora_dash = json.loads(
        Path("deploy/dashboards/lora-rollout-keda.json").read_text(encoding="utf-8")
    )
    assert len(serving_dash["panels"]) >= 4
    assert len(lora_dash["panels"]) >= 2
    assert "vllm:num_requests_waiting" in json.dumps(serving_dash)
    assert "engineroom:slo_burn_rate_5m" in json.dumps(lora_dash)

    slo_spec = yaml.safe_load(Path("deploy/slo/engineroom-slo.yaml").read_text(encoding="utf-8"))
    assert {s["name"] for s in slo_spec["slos"]} == {
        "availability-priority",
        "ttft-latency-p95",
        "adapter-canary-error-rate",
    }
    rec_rules = yaml.safe_load(
        Path("deploy/slo/engineroom-recording-rules.yaml").read_text(encoding="utf-8")
    )
    assert rec_rules["kind"] == "PrometheusRule"
    gen_rules = yaml.safe_load(
        Path("deploy/slo/generated-prometheus-rules.yaml").read_text(encoding="utf-8")
    )
    gen_groups = {g["name"] for g in gen_rules["groups"]}
    assert any("availability-priority" in name for name in gen_groups)
    assert any("ttft-latency-p95" in name for name in gen_groups)
    assert any("adapter-canary-error-rate" in name for name in gen_groups)

    epp_cfg = yaml.safe_load(Path("deploy/gateway/epp-config.yaml").read_text(encoding="utf-8"))
    gw_cls = yaml.safe_load(Path("deploy/gateway/gatewayclass.yaml").read_text(encoding="utf-8"))
    load_prof = yaml.safe_load(
        Path("deploy/profiles/priority-load-step.yaml").read_text(encoding="utf-8")
    )
    assert epp_cfg["kind"] == "EndpointPickerConfig"
    assert gw_cls["kind"] == "GatewayClass"
    assert load_prof["slo_targets"]["critical_availability_min_pct"] >= 99.5

    for chaos_file in ("node-loss.yaml", "oom.yaml", "bad-adapter.yaml"):
        docs = list(
            yaml.safe_load_all(Path("deploy/chaos", chaos_file).read_text(encoding="utf-8"))
        )
        assert docs and all(isinstance(d, dict) and "kind" in d for d in docs)

    for svg_name in (
        "roofline_ada_vs_l4.svg",
        "goodput_and_ablations.svg",
        "breakeven_curve.svg",
    ):
        svg_text = Path("docs/figures", svg_name).read_text(encoding="utf-8")
        assert "<svg" in svg_text and "</svg>" in svg_text

    c8_schema = json.loads(Path("contracts/c8/evidence.schema.json").read_text(encoding="utf-8"))
    evidence = json.loads(Path("evidence.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=evidence, schema=c8_schema)
    ev_ids = {row["id"] for row in evidence["rows"]}
    assert len(ev_ids) >= 20
    assert all(row["level"] == "V1" for row in evidence["rows"])

    readme = Path("README.md").read_text(encoding="utf-8")
    for eid in ev_ids:
        assert f"`{eid}`" in readme

    writeup = Path("docs/writeups/03-single-gpu-serving-study.md").read_text(encoding="utf-8")
    cited_ids = set(
        re.findall(
            r"`((?:study|ablation|parity)-[a-z0-9-]+|cost-breakeven)`",
            writeup,
        )
    )
    assert cited_ids and cited_ids.issubset(ev_ids)
