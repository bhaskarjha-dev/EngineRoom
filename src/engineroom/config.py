"""Configuration loaders for C5 router aliases and dated USD/INR price tables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

DEFAULT_ROUTER_CONFIG = Path("contracts/c5-router-config.yaml")
DEFAULT_PRICES_CONFIG = Path("configs/prices.yaml")


class ModelEndpointConfig(BaseModel):
    """Single primary or fallback model endpoint inside a C5 alias."""

    provider: str
    model: str
    api_mode: str = "openai_compat"
    base_url: str | None = None
    rpm_limit: int = Field(default=60, ge=1)
    timeout_s: float = Field(default=30.0, gt=0.0)


class AliasConfig(BaseModel):
    """Logical model alias resolving to a primary endpoint plus ordered fallbacks."""

    primary: ModelEndpointConfig
    fallbacks: list[ModelEndpointConfig] = Field(default_factory=list)


class GpuRateConfig(BaseModel):
    """GPU hourly list or amortized rate plus theoretical roofline bounds."""

    provider: str
    gpu_name: str
    amortized_usd_per_hour: float | None = Field(default=None, ge=0.0)
    list_usd_per_hour: float | None = Field(default=None, ge=0.0)
    spot_usd_per_hour: float | None = Field(default=None, ge=0.0)
    actual_marginal_inr_per_hour: float = Field(default=0.0, ge=0.0)
    vram_gb: int = Field(ge=1)
    fp16_tflops: float = Field(gt=0.0)
    mem_bandwidth_gbps: float = Field(gt=0.0)
    input_cost_share: float = Field(default=0.25, gt=0.0, lt=1.0)
    output_cost_share: float = Field(default=0.75, gt=0.0, lt=1.0)
    source: str

    @property
    def effective_usd_per_hour(self) -> float:
        if self.list_usd_per_hour is not None:
            return self.list_usd_per_hour
        if self.amortized_usd_per_hour is not None:
            return self.amortized_usd_per_hour
        return 0.0


class TokenRateConfig(BaseModel):
    """Per-million token list pricing in USD."""

    provider: str
    model: str | None = None
    input_per_1m_usd: float = Field(ge=0.0)
    cached_input_per_1m_usd: float = Field(default=0.0, ge=0.0)
    output_per_1m_usd: float = Field(ge=0.0)
    source: str


class PriceTable(BaseModel):
    """Dated USD/INR exchange rate, GPU hourly rates, and hosted API token rates."""

    schema_version: str
    effective_date: str
    usd_to_inr: float = Field(gt=0.0)
    exchange_rate_source: str
    gpu_hourly_rates: dict[str, GpuRateConfig]
    hosted_apis: dict[str, TokenRateConfig]
    models: dict[str, TokenRateConfig]

    def compute_cost(
        self,
        model_id: str,
        input_tokens: int,
        cached_tokens: int,
        output_tokens: int,
    ) -> tuple[float, float]:
        """Compute (cost_usd, cost_inr) for a model call using committed list rates."""
        rate = self.models.get(model_id) or self.hosted_apis.get(model_id)
        if rate is None:
            return 0.0, 0.0
        uncached_in = max(0, input_tokens - cached_tokens)
        usd = (
            (uncached_in / 1_000_000.0) * rate.input_per_1m_usd
            + (cached_tokens / 1_000_000.0) * rate.cached_input_per_1m_usd
            + (output_tokens / 1_000_000.0) * rate.output_per_1m_usd
        )
        inr = usd * self.usd_to_inr
        return round(usd, 8), round(inr, 6)


class WorkloadConfig(BaseModel):
    """Two-part SLO and sweep workload parameters for a benchmark config YAML."""

    name: Literal["citeright-rag", "dutybound-agent", "smoke"]
    trace_path: Path
    ttft_p95_slo_ms: float = Field(default=1000.0, gt=0.0)
    tpot_p95_slo_ms: float = Field(default=100.0, gt=0.0)
    max_requests_per_point: int = Field(default=48, ge=1)


class BenchmarkConfig(BaseModel):
    """Declarative YAML configuration for one serving or ablation study arm."""

    name: str
    study_group: Literal["study", "ablation", "confirm", "smoke"] = "study"
    engine: Literal["vllm", "sglang"]
    engine_version: str
    image_digest: str
    model_id: str
    quantization: Literal["bf16", "fp8", "awq"] = "bf16"
    gpu_profile: str = "rtx-3500-ada-12gb"
    port: int = Field(default=8000, ge=1024, le=65535)
    max_model_len: int = Field(default=2048, ge=256)
    gpu_memory_utilization: float = Field(default=0.88, gt=0.1, le=0.98)
    enable_prefix_caching: bool = True
    enable_lora: bool = False
    lora_modules: list[str] = Field(default_factory=list)
    schema_constrained: bool = False
    speculative_mode: Literal["none", "ngram", "draft"] = "none"
    speculative_draft_model: str | None = None
    extra_engine_args: list[str] = Field(default_factory=list)
    rates_rps: list[float] = Field(default_factory=lambda: [0.5, 1.0, 2.0, 4.0])
    repeats: int = Field(default=3, ge=1)
    workload: WorkloadConfig
    control_arm: str | None = None


def load_models_config(path: Path | None = None) -> dict[str, AliasConfig]:
    """Load C5 alias definitions from YAML."""
    cfg_path = path or Path(os.getenv("ENGINEROOM_ROUTER_CONFIG", str(DEFAULT_ROUTER_CONFIG)))
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    aliases_raw = raw.get("aliases", {})
    return {k: AliasConfig.model_validate(v) for k, v in aliases_raw.items()}


def load_price_table(path: Path | None = None) -> PriceTable:
    """Load dated USD/INR rate table from YAML."""
    cfg_path = path or Path(os.getenv("ENGINEROOM_PRICES_CONFIG", str(DEFAULT_PRICES_CONFIG)))
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return PriceTable.model_validate(raw)


def load_benchmark_config(path: Path) -> BenchmarkConfig:
    """Load and validate a single benchmark study configuration YAML."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return BenchmarkConfig.model_validate(raw)
