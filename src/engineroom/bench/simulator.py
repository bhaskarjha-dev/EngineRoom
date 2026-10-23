"""Offline OpenAI-compatible serving + llm-d priority-shedding gateway simulator for CI and demos."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict


class _ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: str | list[dict[str, Any]]


class _ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = "Qwen/Qwen3-4B"
    messages: list[_ChatMessage] = []
    max_tokens: int | None = 128
    max_completion_tokens: int | None = None
    temperature: float | None = 0.0
    stream: bool = False


def _extract_text(content: str | list[dict[str, Any]]) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))


class SimulatorState:
    """Thread-safe simulated queue, KV-cache, LoRA adapter routing, and fault injection state."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active_adapter = "baseline-extract"
        self.canary_adapter: str | None = None
        self.canary_weight = 0
        self.degraded_adapter: str | None = "bad-adapter-canary"
        self.max_concurrency = 4
        self.inflight = 0
        self.waiting = 0
        self.kv_cache_pct = 0.18
        self.requests_critical_ok = 0
        self.requests_critical_err = 0
        self.requests_best_effort_ok = 0
        self.requests_best_effort_shed = 0
        self.fault_mode: str | None = None
        self.fault_recovered_at: float | None = None


def create_simulator_app(state: SimulatorState | None = None) -> FastAPI:
    """Create FastAPI app simulating vLLM + llm-d InferencePool priority shedding and /metrics."""
    sim_state = state or SimulatorState()
    app = FastAPI(title="EngineRoom llm-d + vLLM Simulator")

    @app.get("/health")
    @app.get("/healthz")
    def health() -> dict[str, Any]:
        with sim_state.lock:
            if sim_state.fault_mode == "oom":
                raise HTTPException(status_code=503, detail="Simulated OOM pod restarting")
            return {"status": "ok", "fault_mode": sim_state.fault_mode}

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        models = ["Qwen/Qwen3-4B", "Qwen/Qwen3-0.6B", sim_state.active_adapter]
        if sim_state.canary_adapter:
            models.append(sim_state.canary_adapter)
        return {
            "object": "list",
            "data": [{"id": m, "object": "model"} for m in dict.fromkeys(models)],
        }

    @app.post("/v1/load_lora_adapter")
    def load_lora(body: dict[str, Any]) -> dict[str, Any]:
        name = str(body.get("lora_name", ""))
        with sim_state.lock:
            sim_state.canary_adapter = name
        return {"status": "loaded", "lora_name": name}

    @app.post("/v1/unload_lora_adapter")
    def unload_lora(body: dict[str, Any]) -> dict[str, Any]:
        name = str(body.get("lora_name", ""))
        with sim_state.lock:
            if sim_state.canary_adapter == name:
                sim_state.canary_adapter = None
                sim_state.canary_weight = 0
        return {"status": "unloaded", "lora_name": name}

    @app.post("/v1/chat/completions")
    async def chat_completions(
        req: _ChatRequest,
        request: Request,
        x_inference_priority: str = Header(default="best-effort", alias="X-Inference-Priority"),
    ) -> Any:
        priority = x_inference_priority.lower()
        with sim_state.lock:
            if sim_state.fault_mode == "node-loss":
                raise HTTPException(status_code=503, detail="Node temporarily draining")
            if sim_state.fault_mode == "bad-adapter" and req.model == sim_state.degraded_adapter:
                sim_state.requests_critical_err += 1
                raise HTTPException(status_code=500, detail="Degraded LoRA schema failure")

            # Priority shedding: under queue saturation, shed best-effort before queueing critical
            if sim_state.inflight >= sim_state.max_concurrency:
                if priority != "critical":
                    sim_state.requests_best_effort_shed += 1
                    raise HTTPException(
                        status_code=429, detail="llm-d gateway shed best-effort under overload"
                    )
                sim_state.waiting += 1
            sim_state.inflight += 1
            sim_state.kv_cache_pct = min(0.95, 0.15 + 0.12 * sim_state.inflight)

        prompt_text = "\n".join(_extract_text(m.content) for m in req.messages)
        max_out = req.max_completion_tokens or req.max_tokens or 128
        doc_id = "RBI-DOR-2026-14"
        clause_id = f"{doc_id}#4.2"
        for line in prompt_text.splitlines():
            if line.startswith("DOC_ID:"):
                doc_id = line.split(":", 1)[1].strip()
            elif line.startswith("CLAUSE_ID:"):
                clause_id = line.split(":", 1)[1].strip()

        answer_json = json.dumps(
            {
                "doc_id": doc_id,
                "clause_id": clause_id,
                "effective_date": "2026-04-01",
                "applicable_entities": ["bank", "nbfc"],
                "obligation_summary": "Maintain daily liquidity reporting and reconciliation.",
                "severity": "mandatory",
            }
        )

        if req.stream:

            async def _stream_events() -> Any:
                try:
                    await asyncio.sleep(0.012 if priority == "critical" else 0.024)
                    words = answer_json.split(" ")
                    for idx, word in enumerate(words):
                        chunk = {
                            "id": f"sim-{int(time.time() * 1000)}",
                            "object": "chat.completion.chunk",
                            "model": req.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "content": word + ("" if idx == len(words) - 1 else " ")
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                        await asyncio.sleep(0.004)
                    done_chunk = {
                        "id": f"sim-{int(time.time() * 1000)}",
                        "object": "chat.completion.chunk",
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": max(32, len(prompt_text.split())),
                            "completion_tokens": len(words),
                            "total_tokens": max(32, len(prompt_text.split())) + len(words),
                        },
                    }
                    yield f"data: {json.dumps(done_chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                    with sim_state.lock:
                        if priority == "critical":
                            sim_state.requests_critical_ok += 1
                        else:
                            sim_state.requests_best_effort_ok += 1
                finally:
                    with sim_state.lock:
                        sim_state.inflight = max(0, sim_state.inflight - 1)
                        sim_state.waiting = max(0, sim_state.waiting - 1)
                        sim_state.kv_cache_pct = max(0.10, 0.15 + 0.12 * sim_state.inflight)

            return StreamingResponse(_stream_events(), media_type="text/event-stream")

        try:
            await asyncio.sleep(0.012 if priority == "critical" else 0.024)
            with sim_state.lock:
                if priority == "critical":
                    sim_state.requests_critical_ok += 1
                else:
                    sim_state.requests_best_effort_ok += 1
            return {
                "id": f"sim-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer_json},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": max(32, len(prompt_text.split())),
                    "completion_tokens": min(max_out, 64),
                    "total_tokens": max(32, len(prompt_text.split())) + min(max_out, 64),
                },
            }
        finally:
            with sim_state.lock:
                sim_state.inflight = max(0, sim_state.inflight - 1)
                sim_state.waiting = max(0, sim_state.waiting - 1)
                sim_state.kv_cache_pct = max(0.10, 0.15 + 0.12 * sim_state.inflight)

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        with sim_state.lock:
            return (
                "\n".join(
                    [
                        "# HELP vllm:num_requests_waiting Number of requests waiting in queue",
                        "# TYPE vllm:num_requests_waiting gauge",
                        f"vllm:num_requests_waiting {sim_state.waiting}",
                        "# HELP vllm:kv_cache_usage_perc KV cache utilization ratio",
                        "# TYPE vllm:kv_cache_usage_perc gauge",
                        f"vllm:kv_cache_usage_perc {sim_state.kv_cache_pct:.4f}",
                        "# HELP engineroom_requests_total Simulated gateway requests",
                        "# TYPE engineroom_requests_total counter",
                        f'engineroom_requests_total{{priority="critical",status="200"}} {sim_state.requests_critical_ok}',
                        f'engineroom_requests_total{{priority="critical",status="500"}} {sim_state.requests_critical_err}',
                        f'engineroom_requests_total{{priority="best-effort",status="200"}} {sim_state.requests_best_effort_ok}',
                        f'engineroom_requests_total{{priority="best-effort",status="429"}} {sim_state.requests_best_effort_shed}',
                    ]
                )
                + "\n"
            )

    return app


@contextmanager
def run_local_simulator(
    port: int = 18080, state: SimulatorState | None = None
) -> Generator[SimulatorState]:
    """Start uvicorn simulator on localhost in a background thread and stop cleanly."""
    sim_state = state or SimulatorState()
    app = create_simulator_app(sim_state)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    try:
        yield sim_state
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
