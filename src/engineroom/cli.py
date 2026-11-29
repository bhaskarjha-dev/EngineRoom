"""Typer CLI entrypoint for all EngineRoom study, evaluation, platform, and evidence workflows."""

from __future__ import annotations

import json
import os
from pathlib import Path

import typer
from rich.console import Console

import engineroom
from engineroom.bench.charts import generate_study_charts
from engineroom.bench.cost import compute_serving_cost_and_breakeven
from engineroom.bench.roofline import generate_roofline_report
from engineroom.bench.runner import run_benchmark_study
from engineroom.config import load_models_config, load_price_table
from engineroom.eval.dataset import generate_extraction_suite
from engineroom.eval.gate import run_nightly_drift_check, run_offline_fixture_parity
from engineroom.evidence import generate_evidence_report
from engineroom.pipeline import collect_pipeline_status, run_gpu_pipeline
from engineroom.platform.drills import (
    audit_cluster,
    compile_sloth_slos,
    deploy_cluster,
    run_canary_drill,
    run_chaos_drill,
    run_priority_load_step,
    teardown_cluster,
)
from engineroom.workloads.generator import generate_trace_corpora

app = typer.Typer(name="engineroom", no_args_is_help=True, add_completion=False)
console = Console()


@app.command()
def version() -> None:
    """Print EngineRoom version."""
    typer.echo(f"engineroom {engineroom.__version__}")


@app.command()
def check_contracts(repo_root: Path = Path(".")) -> None:
    """Validate C5 router config and prices.yaml."""
    aliases = load_models_config(repo_root / "contracts" / "c5-router-config.yaml")
    prices = load_price_table(repo_root / "configs" / "prices.yaml")
    console.print(
        f"[green]Loaded {len(aliases)} C5 aliases and {len(prices.gpu_hourly_rates)} GPU rates[/green]"
    )


@app.command()
def data() -> None:
    """Generate deterministic CiteRight/Dutybound workloads and 500-item C2 extraction suite."""
    wl_manifest = generate_trace_corpora()
    ds_path, card_path = generate_extraction_suite()
    console.print(
        f"[green]Generated workloads {wl_manifest['workloads']} and {ds_path} ({card_path})[/green]"
    )


@app.command()
def quantize(
    model_id: str = typer.Option("Qwen/Qwen3-4B", help="Base Hugging Face model ID"),
    scheme: str = typer.Option("all", help="fp8, awq, adapters, or all"),
) -> None:
    """Run llm-compressor FP8/AWQ quantization and create stand-in PEFT LoRA + merged checkpoints."""
    from engineroom.quantize.create_adapter import create_standin_adapters, merge_adapter_weights
    from engineroom.quantize.registry import register_adapter_in_mlflow
    from engineroom.quantize.run_quant import quantize_checkpoint

    if scheme in {"fp8", "all"}:
        res_fp8 = quantize_checkpoint(model_id=model_id, scheme="fp8")
        console.print(f"[green]FP8 saved:[/green] {res_fp8['output_dir']}")
    if scheme in {"awq", "all"}:
        res_awq = quantize_checkpoint(model_id=model_id, scheme="awq")
        console.print(f"[green]AWQ W4A16 saved:[/green] {res_awq['output_dir']}")
    if scheme in {"adapters", "all"}:
        created = create_standin_adapters(base_model=model_id)
        for name, meta in created.items():
            register_adapter_in_mlflow(
                adapter_name=name,
                adapter_dir=Path("adapters") / name,
                base_model=model_id,
                sha256=meta["sha256"],
            )
        merged = merge_adapter_weights(base_model=model_id)
        console.print(
            f"[green]Adapters registered and merged checkpoint saved:[/green] {merged['output_dir']}"
        )


@app.command(name="eval")
def eval_cmd(
    mode: str = typer.Option("offline", help="offline or live"),
    split: str = typer.Option("test", help="Dataset split"),
    model_id: str = typer.Option("Qwen/Qwen3-4B", help="Base model ID for live parity"),
    max_cases: int | None = typer.Option(None, help="Optional cap for quick live parity checks"),
) -> None:
    """Run C2 extraction parity evaluation and 10,000-resample paired bootstrap CI gate."""
    if mode == "offline":
        res = run_offline_fixture_parity(split=split)
        console.print_json(json.dumps(res))
        return
    if mode == "live":
        from engineroom.eval.live_runner import run_live_quantized_parity

        res = run_live_quantized_parity(base_model=model_id, split=split, max_cases=max_cases)
        console.print_json(json.dumps(res))
        return
    raise typer.BadParameter("mode must be offline or live")


@app.command()
def bench(
    config: Path = typer.Option(..., "--config", help="Benchmark YAML config file"),
    simulator: bool = typer.Option(False, "--simulator", help="Run against local HTTP simulator"),
) -> None:
    """Run a declarative single-GPU or simulator serving sweep."""
    use_sim = simulator or os.getenv("SIMULATOR", "0") == "1"
    res = run_benchmark_study(config, simulator=use_sim)
    console.print(
        f"[green]Completed {res['name']}: goodput={res['goodput_tok_s']} tok/s "
        f"(TTFT p95={res['best_p95_ttft_ms']} ms, TPOT p95={res['best_p95_tpot_ms']} ms)[/green]"
    )


@app.command()
def roofline() -> None:
    """Run GPU roofline measurement and report generation."""
    res = generate_roofline_report()
    console.print(f"[green]Roofline updated with {len(res['points'])} operating points[/green]")


@app.command()
def cost() -> None:
    """Compute $/M tokens at goodput and hosted API break-even curves."""
    res = compute_serving_cost_and_breakeven()
    console.print(f"[green]Cost report updated ({len(res['rows'])} study rows)[/green]")


@app.command()
def slo() -> None:
    """Compile Sloth SLO multi-window burn-rate Prometheus rules."""
    res = compile_sloth_slos()
    console.print(f"[green]Compiled Sloth rules to {res['output_rules']}[/green]")


@app.command()
def up(target: str = typer.Option("kind", help="kind or gke")) -> None:
    """Stand up local kind + simulator cluster or validate cloud preview."""
    console.print_json(json.dumps(deploy_cluster(target=target)))


@app.command()
def down(target: str = typer.Option("kind", help="kind or gke")) -> None:
    """Tear down kind cluster or GKE resources."""
    console.print_json(json.dumps(teardown_cluster(target=target)))


@app.command()
def audit(target: str = typer.Option("kind", help="kind or gke")) -> None:
    """Audit cluster teardown to ensure zero surviving resources."""
    console.print_json(json.dumps(audit_cluster(target=target)))


@app.command(name="step-test")
def step_test(
    repeats: int = typer.Option(3, help="Number of load-step repeats"),
    base_url: str | None = typer.Option(None, help="Optional live gateway URL"),
) -> None:
    """Run KEDA + llm-d priority load-step drill."""
    console.print_json(json.dumps(run_priority_load_step(base_url=base_url, repeats=repeats)))


@app.command()
def canary(
    simulator: bool | None = typer.Option(
        None, "--simulator/--cluster", help="Force local simulator or live kind cluster"
    ),
) -> None:
    """Run AdapterRollout valid promotion and bad-adapter rollback drill."""
    console.print_json(json.dumps(run_canary_drill(simulator=simulator)))


@app.command()
def drift(
    dataset_path: Path = typer.Option(
        Path("eval/cases/cases_core.jsonl"), help="Core extraction case path"
    ),
    sampled_traces_path: Path | None = typer.Option(
        None, help="Optional pre-captured sampled trace predictions JSON"
    ),
    base_url: str | None = typer.Option(
        None, help="Optional OpenAI-compatible serving base URL (e.g. http://127.0.0.1:8000/v1)"
    ),
    model: str = typer.Option("Qwen/Qwen3-4B-FP8", help="Model name on live serving endpoint"),
) -> None:
    """Run nightly Holdout trace-sample drift check."""
    console.print_json(
        json.dumps(
            run_nightly_drift_check(
                dataset_path=dataset_path,
                sampled_traces_path=sampled_traces_path,
                base_url=base_url,
                model=model,
            )
        )
    )


@app.command()
def chaos(
    scenario: str = typer.Option("node-loss", help="node-loss, oom, or bad-adapter"),
    repeats: int = typer.Option(3, help="Number of fault repeats"),
    simulator: bool | None = typer.Option(
        None, "--simulator/--cluster", help="Force local simulator or live kind cluster"
    ),
) -> None:
    """Run 3-repeat staged failover chaos drill."""
    console.print_json(
        json.dumps(run_chaos_drill(scenario=scenario, repeats=repeats, simulator=simulator))
    )


@app.command()
def report() -> None:
    """Regenerate roofline, unit-economics, and SVG study figures."""
    generate_roofline_report()
    compute_serving_cost_and_breakeven()
    charts = generate_study_charts()
    console.print(f"[green]Regenerated roofline, cost, and {len(charts)} SVG charts[/green]")


@app.command()
def evidence() -> None:
    """Compile C8 evidence.json and update README.md evidence table."""
    rep = generate_evidence_report()
    console.print(f"[green]Generated evidence.json with {len(rep['rows'])} rows[/green]")


@app.command(name="gpu-status")
def gpu_status() -> None:
    """Inspect GPU readiness, quantized checkpoints, and study/ablation completion state."""
    console.print_json(json.dumps(collect_pipeline_status()))


@app.command(name="gpu-study")
def gpu_study(
    phase: str = typer.Option(
        "all", help="status, artifacts, smoke, parity, studies, ablations, report, or all"
    ),
    resume: bool = typer.Option(True, "--resume/--no-resume", help="Skip completed measured steps"),
    skip_bf16_if_tight: bool = typer.Option(
        False, "--skip-bf16-if-tight", help="Skip BF16 4B runs if GPU has < 10.5 GB total VRAM"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print planned commands only"),
) -> None:
    """Execute resumable GPU study pipeline with contention guards."""
    res = run_gpu_pipeline(
        phase=phase,
        resume=resume,
        skip_bf16_if_tight=skip_bf16_if_tight,
        dry_run=dry_run,
    )
    console.print_json(json.dumps(res))


@app.command()
def demo() -> None:
    """Run complete offline Stage 2 simulator demo end to end in under 5 minutes."""
    data()
    run_offline_fixture_parity()
    run_benchmark_study(Path("bench/configs/smoke_vllm_qwen3_0.6b.yaml"), simulator=True)
    run_priority_load_step(repeats=1)
    run_canary_drill()
    run_chaos_drill(scenario="bad-adapter", repeats=1)
    run_nightly_drift_check()
    report()
    evidence()
    console.print("[bold green]Offline EngineRoom demo completed cleanly.[/bold green]")


if __name__ == "__main__":
    app()
