"""Custom C5 multi-provider SDK router targeting EngineRoom OpenAI-compatible endpoints."""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from engineroom.config import (
    AliasConfig,
    ModelEndpointConfig,
    PriceTable,
    load_models_config,
    load_price_table,
)
from engineroom.telemetry import TelemetryManager

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class ModelCallResult:
    """Typed structured output plus exact token, latency, and cost accounting."""

    parsed: Any
    raw_text: str
    alias: str
    resolved_model: str
    provider: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_usd: float
    cost_inr: float
    latency_ms: float


class TokenBucket:
    """Async token-bucket limiter for rate-paced requests."""

    def __init__(self, rpm: int) -> None:
        self._rate_per_sec = max(0.1, rpm / 60.0)
        self._capacity = max(1.0, float(rpm) / 4.0)
        self._tokens = self._capacity
        self._updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._updated
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate_per_sec)
            self._updated = now
            if self._tokens < 1.0:
                wait = (1.0 - self._tokens) / self._rate_per_sec
                await asyncio.sleep(wait)
                self._tokens = 0.0
                self._updated = time.monotonic()
            else:
                self._tokens -= 1.0


@dataclass(slots=True)
class ModelRouter:
    """Routes aliases directly across self-hosted EngineRoom vLLM/SGLang and official SDKs."""

    aliases: dict[str, AliasConfig] = field(default_factory=load_models_config)
    prices: PriceTable = field(default_factory=load_price_table)
    telemetry: TelemetryManager = field(default_factory=TelemetryManager)
    offline_mode: bool = field(default_factory=lambda: os.getenv("REPLAY_MODE", "0") == "1")
    usage_log_path: Path | None = None
    on_usage: Callable[[dict[str, Any]], None] | None = None
    _buckets: dict[str, TokenBucket] = field(default_factory=dict, init=False)

    def _bucket_for(self, endpoint: ModelEndpointConfig) -> TokenBucket:
        key = f"{endpoint.provider}:{endpoint.model}"
        if key not in self._buckets:
            self._buckets[key] = TokenBucket(endpoint.rpm_limit)
        return self._buckets[key]

    def _endpoints_for(self, alias: str) -> list[ModelEndpointConfig]:
        cfg = self.aliases[alias]
        return [cfg.primary, *cfg.fallbacks]

    def _record_usage_event(
        self,
        *,
        operation: str,
        tenant_id: str,
        run_id: str,
        result: ModelCallResult,
    ) -> None:
        event = {
            "timestamp": datetime.now(UTC).isoformat(),
            "run_id": run_id,
            "tenant_id": tenant_id,
            "operation": operation,
            "alias": result.alias,
            "resolved_model": result.resolved_model,
            "provider": result.provider,
            "input_tokens": result.input_tokens,
            "cached_tokens": result.cached_tokens,
            "output_tokens": result.output_tokens,
            "cost_usd": result.cost_usd,
            "cost_inr": result.cost_inr,
            "latency_ms": result.latency_ms,
        }
        if self.on_usage is not None:
            self.on_usage(event)
        if self.usage_log_path is not None:
            self.usage_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.usage_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event) + "\n")

    async def generate_structured(
        self,
        *,
        alias: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[TModel],
        tenant_id: str = "tenant_a",
        run_id: str = "local",
        case_id: str | None = None,
        base_url_override: str | None = None,
        model_override: str | None = None,
        max_retries: int = 2,
    ) -> tuple[TModel, ModelCallResult]:
        """Generate schema-validated JSON output via EngineRoom or fallback SDKs."""
        if self.offline_mode:
            payload = response_schema.model_validate(_offline_synthetic_json(user_prompt))
            raw_json = payload.model_dump_json()
            endpoint = self.aliases[alias].primary
            model_name = model_override or endpoint.model
            in_tok = max(32, len((system_prompt + user_prompt).split()))
            out_tok = max(16, len(raw_json.split()))
            usd, inr = self.prices.compute_cost(model_name, in_tok, 0, out_tok)
            with self.telemetry.start_genai_span(
                operation="generate_content",
                provider=endpoint.provider,
                request_model=model_name,
                tenant_id=tenant_id,
                run_id=run_id,
                case_id=case_id,
            ) as span:
                self.telemetry.record_usage(
                    span,
                    response_model=model_name,
                    input_tokens=in_tok,
                    cached_tokens=0,
                    output_tokens=out_tok,
                    cost_usd=usd,
                    cost_inr=inr,
                )
            res = ModelCallResult(
                parsed=payload,
                raw_text=raw_json,
                alias=alias,
                resolved_model=model_name,
                provider=endpoint.provider,
                input_tokens=in_tok,
                cached_tokens=0,
                output_tokens=out_tok,
                cost_usd=usd,
                cost_inr=inr,
                latency_ms=4.2,
            )
            self._record_usage_event(
                operation="generate_content", tenant_id=tenant_id, run_id=run_id, result=res
            )
            return payload, res

        last_err: Exception | None = None
        for endpoint in self._endpoints_for(alias):
            eff_endpoint = endpoint.model_copy(
                update={
                    "base_url": base_url_override or endpoint.base_url,
                    "model": model_override or endpoint.model,
                }
            )
            for attempt in range(max_retries + 1):
                try:
                    await self._bucket_for(eff_endpoint).acquire()
                    with self.telemetry.start_genai_span(
                        operation="generate_content",
                        provider=eff_endpoint.provider,
                        request_model=eff_endpoint.model,
                        tenant_id=tenant_id,
                        run_id=run_id,
                        case_id=case_id,
                    ) as span:
                        start = time.perf_counter()
                        raw_text, in_tok, cached_tok, out_tok = await self._call_endpoint(
                            endpoint=eff_endpoint,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            schema=response_schema.model_json_schema(),
                        )
                        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                        parsed = response_schema.model_validate_json(_strip_json_fences(raw_text))
                        usd, inr = self.prices.compute_cost(
                            eff_endpoint.model, in_tok, cached_tok, out_tok
                        )
                        self.telemetry.record_usage(
                            span,
                            response_model=eff_endpoint.model,
                            input_tokens=in_tok,
                            cached_tokens=cached_tok,
                            output_tokens=out_tok,
                            cost_usd=usd,
                            cost_inr=inr,
                            prompt_text=user_prompt,
                            response_text=raw_text,
                            capture_content=self.telemetry.capture_content,
                        )
                        res = ModelCallResult(
                            parsed=parsed,
                            raw_text=raw_text,
                            alias=alias,
                            resolved_model=eff_endpoint.model,
                            provider=eff_endpoint.provider,
                            input_tokens=in_tok,
                            cached_tokens=cached_tok,
                            output_tokens=out_tok,
                            cost_usd=usd,
                            cost_inr=inr,
                            latency_ms=latency_ms,
                        )
                        self._record_usage_event(
                            operation="generate_content",
                            tenant_id=tenant_id,
                            run_id=run_id,
                            result=res,
                        )
                        return parsed, res
                except Exception as exc:
                    last_err = exc
                    if attempt < max_retries:
                        backoff = (0.2 * (2**attempt)) + random.uniform(0.0, 0.1)  # noqa: S311
                        await asyncio.sleep(backoff)
        raise RuntimeError(f"All endpoints failed for alias '{alias}': {last_err}") from last_err

    async def _call_endpoint(
        self,
        *,
        endpoint: ModelEndpointConfig,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
    ) -> tuple[str, int, int, int]:
        if endpoint.provider == "google":
            from google import genai

            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY not configured")
            async with genai.Client(api_key=api_key).aio as client:
                interaction = await client.interactions.create(
                    model=endpoint.model,
                    system_instruction=system_prompt,
                    input=user_prompt,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                    store=False,
                )
            usage = getattr(interaction, "usage", None)
            in_tok = int(getattr(usage, "total_input_tokens", 0) or 0)
            cached_tok = int(getattr(usage, "total_cached_tokens", 0) or 0)
            out_tok = int(getattr(usage, "total_output_tokens", 0) or 0)
            return (
                str(getattr(interaction, "output_text", None) or "{}"),
                in_tok,
                cached_tok,
                out_tok,
            )

        if endpoint.provider == "anthropic":
            import anthropic

            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY not configured")
            async with anthropic.AsyncAnthropic(api_key=api_key) as client:
                msg = await client.messages.create(
                    model=endpoint.model,
                    max_tokens=1024,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
            text_parts = [
                str(getattr(b, "text", ""))
                for b in msg.content
                if getattr(b, "type", None) == "text"
            ]
            in_tok = int(getattr(msg.usage, "input_tokens", 0) or 0)
            cached_tok = int(getattr(msg.usage, "cache_read_input_tokens", 0) or 0)
            out_tok = int(getattr(msg.usage, "output_tokens", 0) or 0)
            return "\n".join(text_parts), in_tok, cached_tok, out_tok

        import openai

        api_key = (
            os.environ.get("ENGINE_API_KEY", "engineroom-local")
            if endpoint.provider == "engineroom"
            else os.environ.get("OPENAI_API_KEY", "")
        )
        if not api_key:
            raise RuntimeError(f"API key missing for provider '{endpoint.provider}'")

        async with openai.AsyncOpenAI(
            api_key=api_key,
            base_url=endpoint.base_url,
            timeout=endpoint.timeout_s,
        ) as client:
            kwargs: dict[str, Any] = {
                "model": endpoint.model,
                "temperature": 0.0,
                "max_tokens": 512,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "extraction_output", "schema": schema, "strict": True},
                },
            }
            if endpoint.provider == "engineroom":
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            resp = await client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or "{}"
        usage = resp.usage
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        cached_tok = int(
            getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        )
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        return content, in_tok, cached_tok, out_tok


def _strip_json_fences(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        lines = [ln for ln in txt.splitlines() if not ln.strip().startswith("```")]
        txt = "\n".join(lines).strip()
    # Handle Qwen3 thinking blocks if present
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    return txt


def _offline_synthetic_json(user_prompt: str) -> dict[str, Any]:
    """Deterministic fallback extraction payload for REPLAY_MODE=1 tests."""
    doc_id = "RBI-DOR-2026-14"
    clause_id = f"{doc_id}#4.2"
    if "DOC_ID:" in user_prompt:
        for line in user_prompt.splitlines():
            if line.startswith("DOC_ID:"):
                doc_id = line.split(":", 1)[1].strip()
            elif line.startswith("CLAUSE_ID:"):
                clause_id = line.split(":", 1)[1].strip()
    return {
        "doc_id": doc_id,
        "clause_id": clause_id,
        "effective_date": "2026-04-01",
        "applicable_entities": ["bank", "nbfc"],
        "obligation_summary": "Maintain quarterly reconciliation and board reporting.",
        "severity": "mandatory",
    }
