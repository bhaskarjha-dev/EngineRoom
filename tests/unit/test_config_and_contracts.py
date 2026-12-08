"""Unit and contract tests for C5 router config, C6 OpenTelemetry, and price math."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import anyio
import jsonschema
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel

from engineroom.config import load_models_config, load_price_table
from engineroom.llm import ModelRouter
from engineroom.telemetry import JsonListSpanExporter, TelemetryManager


class _ProbeOutput(BaseModel):
    doc_id: str
    clause_id: str
    effective_date: str
    applicable_entities: list[str]
    obligation_summary: str
    severity: str


def test_c5_router_config_and_price_table_load() -> None:
    aliases = load_models_config(Path("contracts/c5-router-config.yaml"))
    assert "chat-default" in aliases
    assert aliases["chat-default"].primary.provider == "engineroom"
    assert aliases["chat-default"].primary.model == "Qwen/Qwen3-4B"

    prices = load_price_table(Path("configs/prices.yaml"))
    assert "rtx-3500-ada-12gb" in prices.gpu_hourly_rates
    assert "l4-24gb-rented-confirm" in prices.gpu_hourly_rates
    assert "qwen3-4b-hosted" in prices.hosted_apis


@given(
    in_tok=st.integers(min_value=0, max_value=500_000),
    cached_share=st.floats(min_value=0.0, max_value=1.0),
    out_tok=st.integers(min_value=0, max_value=50_000),
)
def test_price_computation_monotonic_and_non_negative(
    in_tok: int, cached_share: float, out_tok: int
) -> None:
    prices = load_price_table(Path("configs/prices.yaml"))
    cached = int(in_tok * cached_share)
    usd, inr = prices.compute_cost("Qwen/Qwen3-4B", in_tok, cached, out_tok)
    assert usd >= 0.0
    assert inr >= 0.0
    assert inr >= usd  # INR/USD > 1


def test_c6_telemetry_sanitized_span_and_baggage() -> None:
    exporter = JsonListSpanExporter()
    tm = TelemetryManager(json_exporter=exporter)
    headers = tm.inject_headers(case_id="ext-042")
    ctx = tm.extract_headers(headers)
    with tm.start_genai_span(
        operation="generate_content",
        provider="engineroom",
        request_model="Qwen/Qwen3-4B",
        tenant_id="tenant_a",
        run_id="unit-test",
        parent_context=ctx,
    ) as span:
        tm.record_usage(
            span,
            response_model="Qwen/Qwen3-4B",
            input_tokens=100,
            cached_tokens=40,
            output_tokens=20,
            cost_usd=0.00001,
            cost_inr=0.00085,
            prompt_text="SENSITIVE PROMPT TEXT",
            response_text="SENSITIVE OUTPUT TEXT",
            capture_content=False,
        )
    tm.shutdown()
    assert len(exporter.spans) == 1
    attrs = exporter.spans[0]["attributes"]
    assert attrs["gen_ai.provider.name"] == "engineroom"
    assert attrs["app.eval.case_id"] == "ext-042"
    assert "gen_ai.input.messages" not in attrs
    assert "gen_ai.output.messages" not in attrs


def test_c5_offline_router_and_c6_fixture_validate() -> None:
    router = ModelRouter(offline_mode=True)

    async def _run() -> None:
        parsed, res = await router.generate_structured(
            alias="chat-default",
            system_prompt="Extract regulatory fields.",
            user_prompt="DOC_ID: RBI-DOR-2026-14\nCLAUSE_ID: RBI-DOR-2026-14#5.1\nText.",
            response_schema=_ProbeOutput,
            case_id="ext-001",
        )
        assert parsed.doc_id == "RBI-DOR-2026-14"
        assert parsed.clause_id == "RBI-DOR-2026-14#5.1"
        assert res.cost_inr >= 0.0

    anyio.run(_run)

    trace_fixture = json.loads(Path("contracts/c6/sample_trace.json").read_text(encoding="utf-8"))
    assert trace_fixture[0]["attributes"]["gen_ai.provider.name"] == "engineroom"

    c8_schema = json.loads(Path("contracts/c8/evidence.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(c8_schema)


def test_c5_live_engineroom_router_with_loopback_http_and_sanitized_otel() -> None:
    exporter = JsonListSpanExporter()
    tm = TelemetryManager(json_exporter=exporter)
    router = ModelRouter(telemetry=tm, offline_mode=False)
    captured_requests: list[dict[str, Any]] = []

    payload = {
        "id": "chatcmpl-local-test",
        "object": "chat.completion",
        "model": "Qwen/Qwen3-4B",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "doc_id": "RBI-DOR-2026-14",
                            "clause_id": "RBI-DOR-2026-14#4.1",
                            "effective_date": "2026-04-01",
                            "applicable_entities": ["bank"],
                            "obligation_summary": "Maintain LCR buffer cleanly.",
                            "severity": "mandatory",
                        }
                    ),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 32,
            "total_tokens": 152,
            "prompt_tokens_details": {"cached_tokens": 80},
        },
    }

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            captured_requests.append(json.loads(raw_body))
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    async def _run() -> None:
        parsed, res = await router.generate_structured(
            alias="chat-default",
            system_prompt="Extract regulatory JSON.",
            user_prompt="SECRET RAW INPUT TEXT",
            response_schema=_ProbeOutput,
            case_id="ext-099",
            base_url_override=f"http://127.0.0.1:{port}/v1",
        )
        assert parsed.doc_id == "RBI-DOR-2026-14"
        assert res.input_tokens == 120
        assert res.cached_tokens == 80
        assert res.output_tokens == 32
        assert res.cost_usd > 0.0 and res.cost_inr > 0.0

    try:
        anyio.run(_run)
    finally:
        server.shutdown()
        server.server_close()

    tm.shutdown()
    assert len(captured_requests) == 1
    assert captured_requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert len(exporter.spans) == 1
    attrs = exporter.spans[0]["attributes"]
    assert attrs["gen_ai.provider.name"] == "engineroom"
    assert attrs["app.eval.case_id"] == "ext-099"
    assert "SECRET RAW INPUT TEXT" not in json.dumps(exporter.spans)
