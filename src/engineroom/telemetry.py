"""Single pinned C6 OpenTelemetry GenAI semantic conventions module (no external SaaS)."""

from __future__ import annotations

import json
import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from opentelemetry import baggage, trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.propagate import extract, inject
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Status, StatusCode
from opentelemetry.util.genai.version import __version__ as GENAI_SEMCONV_VERSION

PINNED_GENAI_SEMCONV_VERSION = GENAI_SEMCONV_VERSION


class JsonListSpanExporter(SpanExporter):
    """In-memory and optional JSON file exporter for sanitized C6 trace verification."""

    def __init__(self, output_path: Path | None = None) -> None:
        self.spans: list[dict[str, Any]] = []
        self._output_path = output_path

    def export(self, spans: Any) -> SpanExportResult:
        for span in spans:
            if not isinstance(span, ReadableSpan):
                continue
            attrs = dict(span.attributes or {})
            record = {
                "name": span.name,
                "trace_id": format(span.context.trace_id, "032x") if span.context else "",
                "span_id": format(span.context.span_id, "016x") if span.context else "",
                "parent_span_id": format(span.parent.span_id, "016x") if span.parent else None,
                "status": span.status.status_code.name,
                "attributes": attrs,
                "semconv_version": PINNED_GENAI_SEMCONV_VERSION,
            }
            self.spans.append(record)
        if self._output_path is not None:
            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            self._output_path.write_text(json.dumps(self.spans, indent=2), encoding="utf-8")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


@dataclass(slots=True)
class TelemetryManager:
    """Encapsulates TracerProvider setup, W3C propagation, and sanitized GenAI spans."""

    service_name: str = "engineroom"
    capture_content: bool = field(
        default_factory=lambda: os.getenv("TRACE_LOG_CONTENT", "false").lower() == "true"
    )
    otlp_endpoint: str | None = field(
        default_factory=lambda: os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or None
    )
    json_exporter: JsonListSpanExporter = field(default_factory=JsonListSpanExporter)
    _provider: TracerProvider = field(init=False)
    _tracer: trace.Tracer = field(init=False)

    def __post_init__(self) -> None:
        resource = Resource.create({"service.name": self.service_name})
        self._provider = TracerProvider(resource=resource)
        self._provider.add_span_processor(SimpleSpanProcessor(self.json_exporter))
        if self.otlp_endpoint:
            self._provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=self.otlp_endpoint))
            )
        self._tracer = self._provider.get_tracer("engineroom.telemetry", "0.1.0")

    def current_trace_id(self) -> str:
        span = trace.get_current_span()
        ctx = span.get_span_context()
        if ctx and ctx.is_valid:
            return format(ctx.trace_id, "032x")
        return "0" * 32

    @staticmethod
    def extract_headers(headers: Mapping[str, str]) -> Context:
        """Extract incoming W3C traceparent and baggage headers."""
        return extract(dict(headers))

    @staticmethod
    def inject_headers(
        carrier: dict[str, str] | None = None,
        case_id: str | None = None,
    ) -> dict[str, str]:
        """Inject W3C traceparent and optional app.eval.case_id baggage into outbound headers."""
        out = dict(carrier or {})
        ctx: Context | None = None
        if case_id:
            ctx = baggage.set_baggage("app.eval.case_id", case_id)
        inject(out, context=ctx)
        return out

    @contextmanager
    def start_genai_span(
        self,
        *,
        operation: str,
        provider: str,
        request_model: str,
        tenant_id: str,
        run_id: str,
        case_id: str | None = None,
        parent_context: Context | None = None,
    ) -> Generator[trace.Span]:
        """Open a sanitized OpenTelemetry GenAI span propagating W3C baggage."""
        bag_case = case_id or baggage.get_baggage("app.eval.case_id", context=parent_context)
        attrs: dict[str, Any] = {
            "gen_ai.operation.name": operation,
            "gen_ai.provider.name": provider,
            "gen_ai.request.model": request_model,
            "app.tenant": tenant_id,
            "app.run_id": run_id,
            "app.genai_semconv_version": PINNED_GENAI_SEMCONV_VERSION,
        }
        if bag_case:
            attrs["app.eval.case_id"] = str(bag_case)

        with self._tracer.start_as_current_span(
            f"{operation} {request_model}",
            context=parent_context,
            attributes=attrs,
        ) as span:
            try:
                yield span
            except Exception as exc:
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                span.set_attribute("error.type", type(exc).__name__)
                raise

    @staticmethod
    def record_usage(
        span: trace.Span,
        *,
        response_model: str,
        input_tokens: int,
        cached_tokens: int,
        output_tokens: int,
        cost_usd: float,
        cost_inr: float,
        prompt_text: str | None = None,
        response_text: str | None = None,
        capture_content: bool = False,
    ) -> None:
        """Attach required C6 token and cost attributes while keeping content out by default."""
        span.set_attribute("gen_ai.response.model", response_model)
        span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
        span.set_attribute("gen_ai.usage.cache_read.input_tokens", cached_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
        span.set_attribute("app.cost_usd", cost_usd)
        span.set_attribute("app.cost_inr", cost_inr)
        if capture_content and prompt_text is not None:
            span.set_attribute("gen_ai.input.messages", prompt_text[:1000])
        if capture_content and response_text is not None:
            span.set_attribute("gen_ai.output.messages", response_text[:1000])

    def shutdown(self) -> None:
        self._provider.shutdown()
