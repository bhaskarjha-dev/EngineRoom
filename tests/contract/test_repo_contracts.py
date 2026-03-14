"""Contract verification suite for C1, C2, C5, C6, C7, and C8 schemas and artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema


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
