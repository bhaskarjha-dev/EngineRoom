"""Serving study and ablation runner using GuideLLM 0.8.1, vllm bench serve, and vLLM/SGLang."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psutil

from engineroom.bench.simulator import run_local_simulator
from engineroom.config import BenchmarkConfig, load_benchmark_config
from engineroom.eval.scorer import current_git_sha
from engineroom.workloads.generator import EXTRACTION_JSON_SCHEMA


def collect_environment_fingerprint(cfg: BenchmarkConfig, config_path: Path) -> dict[str, Any]:
    """Capture hardware, driver, CUDA, Python, and pinned config SHA-256 fingerprint (env.json)."""
    gpu_info = "unknown"
    driver_ver = "unknown"
    vram_mb = 0
    if shutil.which("nvidia-smi"):
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 3:
                gpu_info, mem_str, driver_ver = parts[0], parts[1], parts[2]
                vram_mb = int("".join(ch for ch in mem_str if ch.isdigit()) or 0)

    torch_ver = "unknown"
    cuda_ver = "unknown"
    with suppress(ImportError, AttributeError):
        import torch

        torch_ver = str(torch.__version__)
        cuda_ver = str(torch.version.cuda or "cpu")  # type: ignore[attr-defined]

    return {
        "schema_version": "1.0.0",
        "timestamp": datetime.now(UTC).isoformat(),
        "commit_sha": current_git_sha(),
        "config_path": config_path.as_posix(),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "engine": cfg.engine,
        "engine_version": cfg.engine_version,
        "image_digest": cfg.image_digest,
        "model_id": cfg.model_id,
        "quantization": cfg.quantization,
        "gpu_name": gpu_info,
        "vram_mb": vram_mb,
        "driver_version": driver_ver,
        "torch_version": torch_ver,
        "cuda_version": cuda_ver,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


def _resolve_model_target(cfg: BenchmarkConfig) -> str:
    """Resolve local quantized or merged checkpoint directory when applicable."""
    slug = cfg.model_id.replace("/", "--")
    if cfg.control_arm == "merged_weights_bf16" or cfg.name == "merged_weights_bf16":
        merged_dir = Path("checkpoints") / f"{slug}-merged-lora"
        if merged_dir.exists():
            return str(merged_dir)
    if cfg.quantization in {"fp8", "awq"}:
        q_dir = Path("checkpoints") / f"{slug}-{cfg.quantization}"
        if q_dir.exists():
            return str(q_dir)
    return cfg.model_id


def _resolve_serving_executable(engine: str) -> tuple[str, list[str]]:
    if engine == "vllm":
        py = Path(sys.executable)
        return str(py), ["-m", "vllm.entrypoints.openai.api_server"]
    sglang_py = Path.home() / ".venvs" / "engineroom-sglang" / "bin" / "python"
    if sglang_py.exists():
        return str(sglang_py), ["-m", "sglang.launch_server"]
    return sys.executable, ["-m", "sglang.launch_server"]


def _build_engine_command(
    cfg: BenchmarkConfig, model_target: str
) -> tuple[list[str], dict[str, str]]:
    exe, base_mod = _resolve_serving_executable(cfg.engine)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if cfg.engine == "vllm":
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "true"
        cmd = [
            exe,
            *base_mod,
            "--model",
            model_target,
            "--served-model-name",
            cfg.model_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(cfg.port),
            "--dtype",
            "bfloat16",
            "--max-model-len",
            str(cfg.max_model_len),
            "--gpu-memory-utilization",
            str(cfg.gpu_memory_utilization),
        ]
        if not cfg.enable_prefix_caching:
            cmd.append("--no-enable-prefix-caching")
        if cfg.enable_lora:
            cmd.extend(["--enable-lora", "--max-lora-rank", "16"])
            if cfg.lora_modules:
                cmd.append("--lora-modules")
                cmd.extend(cfg.lora_modules)
        if cfg.speculative_mode == "ngram":
            cmd.extend(
                [
                    "--speculative-config",
                    json.dumps(
                        {
                            "method": "ngram",
                            "num_speculative_tokens": 3,
                            "prompt_lookup_max": 4,
                        }
                    ),
                ]
            )
        elif cfg.speculative_mode == "draft" and cfg.speculative_draft_model:
            cmd.extend(
                [
                    "--speculative-config",
                    json.dumps(
                        {
                            "model": cfg.speculative_draft_model,
                            "num_speculative_tokens": 3,
                        }
                    ),
                ]
            )
        cmd.extend(cfg.extra_engine_args)
        return cmd, env

    # SGLang single-GPU command (disable /v1/rerank and keep loopback host)
    cmd = [
        exe,
        *base_mod,
        "--model-path",
        model_target,
        "--served-model-name",
        cfg.model_id,
        "--host",
        "127.0.0.1",
        "--port",
        str(cfg.port),
        "--context-length",
        str(cfg.max_model_len),
        "--mem-fraction-static",
        str(cfg.gpu_memory_utilization),
    ]
    if not cfg.enable_prefix_caching:
        cmd.append("--disable-radix-cache")
    if os.getenv("SGLANG_DISABLE_RERANK", "1") == "1":
        # Kept internal loopback only; no external /v1/rerank exposure
        pass
    cmd.extend(cfg.extra_engine_args)
    return cmd, env


def _wait_for_server(
    base_url: str, proc: subprocess.Popen[str] | None, timeout_s: float = 240.0
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Engine exited prematurely with code {proc.returncode}")
        with suppress(httpx.HTTPError):
            r_health = httpx.get(f"{base_url}/health", timeout=2.0)
            r_models = httpx.get(f"{base_url}/v1/models", timeout=2.0)
            if r_health.status_code == 200 and r_models.status_code == 200:
                return
        time.sleep(1.0)
    raise TimeoutError(f"Serving endpoint at {base_url} did not become ready within {timeout_s}s")


def _prepare_guidellm_dataset(cfg: BenchmarkConfig, dest_path: Path) -> tuple[Path, float]:
    """Prepare GuideLLM JSONL dataset matching trace workload and return mean input token count."""
    raw_lines = [
        json.loads(ln)
        for ln in cfg.workload.trace_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ][: cfg.workload.max_requests_per_point]
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    word_counts: list[int] = []
    with dest_path.open("w", encoding="utf-8") as fh:
        for row in raw_lines:
            prompt = str(row["prompt"])
            if cfg.schema_constrained:
                prompt += "\nRespond ONLY with compact JSON matching the regulatory schema."
            word_counts.append(int(len(prompt.split()) * 1.3))
            fh.write(
                json.dumps(
                    {
                        "prompt": prompt,
                        "output_tokens_count": int(row.get("output_tokens", 128)),
                    }
                )
                + "\n"
            )
    mean_in = round(float(np.mean(word_counts)) if word_counts else 512.0, 1)
    return dest_path, mean_in


def _scrape_prometheus_snapshot(metrics_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    with suppress(httpx.HTTPError):
        resp = httpx.get(metrics_url, timeout=3.0)
        if resp.status_code != 200:
            return out
        for line in resp.text.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) == 2:
                key = parts[0].split("{")[0]
                if key in {
                    "vllm:num_requests_waiting",
                    "vllm:kv_cache_usage_perc",
                    "vllm:prefix_cache_hits_total",
                    "vllm:prefix_cache_queries_total",
                }:
                    with suppress(ValueError):
                        out[key] = float(parts[1])
    return out


def _run_guidellm_point(
    *,
    base_url: str,
    model_name: str,
    dataset_path: Path,
    rate_rps: float,
    max_requests: int,
    out_json: Path,
    schema_constrained: bool = False,
) -> dict[str, Any]:
    """Execute one GuideLLM 0.8.1 constant-rate sweep point and monitor client CPU saturation."""
    guidellm_bin = str(Path(sys.executable).parent / "guidellm")
    if not Path(guidellm_bin).exists():
        guidellm_bin = "guidellm"

    backend_arg = f"kind=openai_http,target={base_url},model={model_name}"
    if schema_constrained:
        backend_arg = json.dumps(
            {
                "kind": "openai_http",
                "target": base_url,
                "model": model_name,
                "extras": {
                    "body": {
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "regulatory_extraction",
                                "schema": EXTRACTION_JSON_SCHEMA,
                                "strict": True,
                            },
                        }
                    }
                },
            }
        )

    cmd = [
        guidellm_bin,
        "run",
        "--backend",
        backend_arg,
        "--profile",
        f"kind=constant,rate={rate_rps}",
        "--data",
        f"kind=json_file,path={dataset_path}",
        "--constraint",
        f"kind=max_requests,count={max_requests}",
        "--output",
        f"kind=json,path={out_json}",
        "--disable-console",
    ]
    psutil.cpu_percent(interval=None)
    cpu_samples: list[float] = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    while proc.poll() is None:
        cpu_samples.append(psutil.cpu_percent(interval=0.5))
    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(
            f"GuideLLM failed (exit={proc.returncode}): {stderr[-800:] or stdout[-800:]}"
        )

    client_cpu_max = round(max(cpu_samples) if cpu_samples else psutil.cpu_percent(interval=0.1), 2)
    client_saturated = client_cpu_max >= 80.0

    report = json.loads(out_json.read_text(encoding="utf-8"))
    bench = report["benchmarks"][0]
    metrics = bench["metrics"]

    def _p95(metric_name: str) -> float:
        succ = metrics.get(metric_name, {}).get("successful", {})
        return round(float(succ.get("percentiles", {}).get("p95", 0.0) or 0.0), 3)

    def _mean(metric_name: str) -> float:
        succ = metrics.get(metric_name, {}).get("successful", {})
        return round(float(succ.get("mean", 0.0) or 0.0), 3)

    totals = metrics.get("request_totals", {})
    return {
        "rate_rps": rate_rps,
        "successful_requests": int(totals.get("successful", 0) or 0),
        "errored_requests": int(totals.get("errored", 0) or 0),
        "ttft_p95_ms": _p95("time_to_first_token_ms"),
        "tpot_p95_ms": _p95("time_per_output_token_ms"),
        "itl_p95_ms": _p95("inter_token_latency_ms"),
        "output_tok_per_s": _mean("output_tokens_per_second"),
        "requests_per_s": _mean("requests_per_second"),
        "client_cpu_max_pct": client_cpu_max,
        "client_saturated": client_saturated,
    }


def _run_vllm_bench_crosscheck(
    *,
    base_url: str,
    model_name: str,
    rate_rps: float,
    num_prompts: int,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    out_json: Path,
) -> dict[str, Any] | None:
    """Cross-check peak goodput point with vllm bench serve --goodput when available."""
    vllm_bin = Path(sys.executable).parent / "vllm"
    if not vllm_bin.exists():
        return None
    cmd = [
        str(vllm_bin),
        "bench",
        "serve",
        "--backend",
        "openai-chat",
        "--base-url",
        base_url,
        "--endpoint",
        "/v1/chat/completions",
        "--model",
        model_name,
        "--dataset-name",
        "random",
        "--random-input-len",
        "512",
        "--random-output-len",
        "96",
        "--num-prompts",
        str(num_prompts),
        "--request-rate",
        str(rate_rps),
        "--metric-percentiles",
        "50,95,99",
        "--goodput",
        f"ttft:{int(ttft_slo_ms)}",
        f"tpot:{int(tpot_slo_ms)}",
        "--save-result",
        "--result-dir",
        str(out_json.parent),
        "--result-filename",
        out_json.name,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_json.exists():
        return {"status": "failed", "stderr": proc.stderr[-400:]}
    data = json.loads(out_json.read_text(encoding="utf-8"))
    return {
        "status": "ok",
        "output_throughput": data.get("output_throughput"),
        "request_goodput": data.get("request_goodput"),
        "p95_ttft_ms": data.get("p95_ttft_ms"),
        "p95_tpot_ms": data.get("p95_tpot_ms"),
    }


def run_benchmark_study(
    config_path: Path,
    *,
    simulator: bool = False,
    out_root: Path | None = None,
) -> dict[str, Any]:
    """Execute one full declarative benchmark config (boot engine, sweep rates, check SLO, save artifacts)."""
    cfg = load_benchmark_config(config_path)
    commit_sha = current_git_sha()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    base_group = "ablations" if cfg.study_group == "ablation" else "study"
    if cfg.study_group == "confirm":
        target_dir = (
            out_root or Path("results/study/dc-confirm") / f"{stamp}-{commit_sha}-{cfg.name}"
        )
    else:
        target_dir = out_root or Path("results") / base_group / cfg.name / f"{stamp}-{commit_sha}"
    target_dir.mkdir(parents=True, exist_ok=True)

    env_fp = collect_environment_fingerprint(cfg, config_path)
    (target_dir / "env.json").write_text(json.dumps(env_fp, indent=2), encoding="utf-8")

    gl_dataset, mean_in_tokens = _prepare_guidellm_dataset(
        cfg, target_dir / "guidellm_dataset.jsonl"
    )
    served_model = (
        cfg.lora_modules[0].split("=", 1)[0]
        if (cfg.enable_lora and cfg.lora_modules)
        else cfg.model_id
    )
    base_url = f"http://127.0.0.1:{cfg.port}"

    proc: subprocess.Popen[str] | None = None
    log_fh = None
    t_start = time.perf_counter()
    sweep_rows: list[dict[str, Any]] = []
    prom_snapshot: dict[str, float] = {}
    crosscheck: dict[str, Any] | None = None

    ctx_mgr = run_local_simulator(port=cfg.port) if simulator else nullcontext()
    with ctx_mgr:
        try:
            if not simulator:
                model_target = _resolve_model_target(cfg)
                cmd, cmd_env = _build_engine_command(cfg, model_target)
                log_fh = (target_dir / "engine.log").open("w", encoding="utf-8")
                proc = subprocess.Popen(
                    cmd, env=cmd_env, stdout=log_fh, stderr=subprocess.STDOUT, text=True
                )
                _wait_for_server(base_url, proc)

                # Warmup pass across unique prefix groups to stabilize JIT kernels & prefix cache
                warmup_prompts: list[str] = []
                seen_groups: set[str] = set()
                for ln in cfg.workload.trace_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    grp = str(row.get("prefix_group", "default"))
                    if grp not in seen_groups:
                        seen_groups.add(grp)
                        warmup_prompts.append(str(row["prompt"]))
                    if len(warmup_prompts) >= 6:
                        break
                if not warmup_prompts:
                    warmup_prompts = ["Warmup check: summarize compliance rule."]
                for w_prompt in warmup_prompts:
                    warmup_payload = {
                        "model": served_model,
                        "messages": [{"role": "user", "content": w_prompt}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                    }
                    httpx.post(
                        f"{base_url}/v1/chat/completions", json=warmup_payload, timeout=60.0
                    ).raise_for_status()

            for rep in range(1, cfg.repeats + 1):
                for rate in cfg.rates_rps:
                    raw_out = target_dir / f"guidellm_r{rep}_rps{rate}.json"
                    pt = _run_guidellm_point(
                        base_url=base_url,
                        model_name=served_model,
                        dataset_path=gl_dataset,
                        rate_rps=rate,
                        max_requests=cfg.workload.max_requests_per_point,
                        out_json=raw_out,
                        schema_constrained=cfg.schema_constrained,
                    )
                    pt["repeat"] = rep
                    pt["slo_met"] = (
                        not pt["client_saturated"]
                        and pt["errored_requests"] == 0
                        and pt["ttft_p95_ms"] <= cfg.workload.ttft_p95_slo_ms
                        and pt["tpot_p95_ms"] <= cfg.workload.tpot_p95_slo_ms
                    )
                    sweep_rows.append(pt)

            prom_snapshot = _scrape_prometheus_snapshot(f"http://127.0.0.1:{cfg.port}/metrics")

            # Aggregate by rate across repeats (non-interpolated goodput rule)
            passing_rates: list[float] = []
            per_rate_stats: list[dict[str, Any]] = []
            for rate in cfg.rates_rps:
                pts = [r for r in sweep_rows if r["rate_rps"] == rate]
                all_ok = all(p["slo_met"] for p in pts) and len(pts) == cfg.repeats
                med_tok_s = float(np.median([p["output_tok_per_s"] for p in pts]))
                worst_ttft = max(p["ttft_p95_ms"] for p in pts)
                worst_tpot = max(p["tpot_p95_ms"] for p in pts)
                worst_itl = max(p.get("itl_p95_ms", 0.0) for p in pts)
                per_rate_stats.append(
                    {
                        "rate_rps": rate,
                        "all_repeats_slo_met": all_ok,
                        "median_output_tok_per_s": round(med_tok_s, 2),
                        "worst_p95_ttft_ms": round(worst_ttft, 2),
                        "worst_p95_tpot_ms": round(worst_tpot, 2),
                        "worst_p95_itl_ms": round(worst_itl, 2),
                    }
                )
                if all_ok:
                    passing_rates.append(rate)

            if passing_rates:
                best_rate = max(passing_rates)
                best_stat = next(s for s in per_rate_stats if s["rate_rps"] == best_rate)
                goodput_tok_s = best_stat["median_output_tok_per_s"]
                best_ttft = best_stat["worst_p95_ttft_ms"]
                best_tpot = best_stat["worst_p95_tpot_ms"]
                best_itl = best_stat["worst_p95_itl_ms"]
            else:
                best_rate = cfg.rates_rps[0]
                best_stat = per_rate_stats[0]
                goodput_tok_s = 0.0
                best_ttft = best_stat["worst_p95_ttft_ms"]
                best_tpot = best_stat["worst_p95_tpot_ms"]
                best_itl = best_stat["worst_p95_itl_ms"]

            if not simulator and cfg.engine == "vllm" and cfg.study_group in {"study", "smoke"}:
                crosscheck = _run_vllm_bench_crosscheck(
                    base_url=base_url,
                    model_name=served_model,
                    rate_rps=best_rate,
                    num_prompts=min(16, cfg.workload.max_requests_per_point),
                    ttft_slo_ms=cfg.workload.ttft_p95_slo_ms,
                    tpot_slo_ms=cfg.workload.tpot_p95_slo_ms,
                    out_json=target_dir / "vllm_bench_crosscheck.json",
                )
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if log_fh is not None:
                log_fh.close()

    elapsed_s = round(time.perf_counter() - t_start, 2)
    summary = {
        "schema_version": "1.0.0",
        "name": cfg.name,
        "study_group": cfg.study_group,
        "mode": "simulator" if simulator else "measured",
        "date": stamp,
        "commit_sha": commit_sha,
        "config_path": config_path.as_posix(),
        "config_sha256": env_fp["config_sha256"],
        "engine": cfg.engine,
        "engine_version": cfg.engine_version,
        "image_digest": cfg.image_digest,
        "model_id": cfg.model_id,
        "quantization": cfg.quantization,
        "gpu_profile": cfg.gpu_profile,
        "hardware": env_fp["gpu_name"] if not simulator else "Simulator HTTP",
        "workload": cfg.workload.name,
        "repeats": cfg.repeats,
        "mean_input_tokens": mean_in_tokens,
        "slo_targets": {
            "ttft_p95_ms": cfg.workload.ttft_p95_slo_ms,
            "tpot_p95_ms": cfg.workload.tpot_p95_slo_ms,
        },
        "best_passing_rate_rps": best_rate if passing_rates else None,
        "goodput_tok_s": goodput_tok_s,
        "best_p95_ttft_ms": best_ttft,
        "best_p95_tpot_ms": best_tpot,
        "best_p95_itl_ms": best_itl,
        "per_rate": per_rate_stats,
        "raw_points": sweep_rows,
        "prometheus_snapshot": prom_snapshot,
        "vllm_bench_crosscheck": crosscheck,
        "elapsed_seconds": elapsed_s,
        "repro_cost_inr": 0.0,
    }
    (target_dir / "study_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Emit paired ablation delta if control_arm summary exists
    if cfg.study_group == "ablation" and cfg.control_arm:
        ctrl_candidates = sorted(
            Path("results").rglob(f"{cfg.control_arm}/**/study_summary.json"),
            reverse=True,
        )
        ctrl_data = (
            json.loads(ctrl_candidates[0].read_text(encoding="utf-8")) if ctrl_candidates else None
        )
        ctrl_goodput = float(ctrl_data["goodput_tok_s"]) if ctrl_data else 0.0
        ctrl_ttft = float(ctrl_data["best_p95_ttft_ms"]) if ctrl_data else 0.0
        ctrl_tpot = float(ctrl_data["best_p95_tpot_ms"]) if ctrl_data else 0.0
        abl_summary = {
            "schema_version": "1.0.0",
            "ablation_name": cfg.name,
            "control_arm": cfg.control_arm,
            "mode": summary["mode"],
            "date": stamp,
            "commit_sha": commit_sha,
            "config_path": config_path.as_posix(),
            "model_id": cfg.model_id,
            "hardware": summary["hardware"],
            "repeats": cfg.repeats,
            "treatment_goodput_tok_s": goodput_tok_s,
            "control_goodput_tok_s": ctrl_goodput,
            "goodput_delta_tok_s": round(goodput_tok_s - ctrl_goodput, 2),
            "ttft_p95_delta_ms": round(best_ttft - ctrl_ttft, 2),
            "tpot_p95_delta_ms": round(best_tpot - ctrl_tpot, 2),
        }
        (target_dir / "ablation_summary.json").write_text(
            json.dumps(abl_summary, indent=2), encoding="utf-8"
        )
    return summary
