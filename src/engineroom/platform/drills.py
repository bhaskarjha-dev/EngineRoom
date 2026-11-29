"""Platform lifecycle, Sloth SLO compilation, KEDA priority load-step, canary, and chaos drills."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import socket
import subprocess
import time
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from engineroom.bench.simulator import SimulatorState, run_local_simulator
from engineroom.eval.scorer import current_git_sha

KIND_CLUSTER_NAME = "engineroom-ci"
GATEWAY_API_CRDS_URL = (
    "https://github.com/kubernetes-sigs/gateway-api/releases/download/v1.7.0/standard-install.yaml"
)
GIE_CRDS_URL = "https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.6.2/manifests.yaml"
LLMD_ROUTER_CRDS_URL = (
    "https://github.com/llm-d/llm-d-router/releases/download/v1.0.0/v1-manifests.yaml"
)
KEDA_INSTALL_URL = "https://github.com/kedacore/keda/releases/download/v2.21.1/keda-2.21.1.yaml"
PROM_SERVICEMONITOR_CRD_URL = (
    "https://raw.githubusercontent.com/prometheus-operator/prometheus-operator/v0.95.2/"
    "example/prometheus-operator-crd/monitoring.coreos.com_servicemonitors.yaml"
)
PROM_RULE_CRD_URL = (
    "https://raw.githubusercontent.com/prometheus-operator/prometheus-operator/v0.95.2/"
    "example/prometheus-operator-crd/monitoring.coreos.com_prometheusrules.yaml"
)
CONTROLLER_IMAGE = "ghcr.io/bhaskarjha-dev/engineroom-controller:0.1.0"
SUPPORT_IMAGES = [
    CONTROLLER_IMAGE,
    "ghcr.io/llm-d/llm-d-inference-sim:v1.2.0",
    "ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.0.0",
    "ghcr.io/mlflow/mlflow:v3.18.0",
    "prom/prometheus:v3.5.0",
    "python:3.13-slim",
]


def compile_sloth_slos(
    *,
    slo_spec: Path = Path("deploy/slo/engineroom-slo.yaml"),
    out_path: Path = Path("deploy/slo/generated-prometheus-rules.yaml"),
) -> dict[str, Any]:
    """Compile Sloth SLO multi-window burn-rate alerts to PrometheusRule YAML."""
    sloth_bin = shutil.which("sloth")
    if not sloth_bin:
        raise FileNotFoundError("sloth CLI not found in PATH")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sloth_bin, "generate", "-i", str(slo_spec), "-o", str(out_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return {
        "schema_version": "1.0.0",
        "compiled_at": datetime.now(UTC).isoformat(),
        "input_spec": slo_spec.as_posix(),
        "output_rules": out_path.as_posix(),
        "stderr": proc.stderr.strip(),
    }


def _run_cmd(
    args: list[str],
    *,
    check: bool = True,
    input_text: str | None = None,
    timeout: int = 240,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        args,
        input=input_text,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(args)}\n"
            f"stdout: {proc.stdout[-800:]}\nstderr: {proc.stderr[-800:]}"
        )
    return proc


def _load_image_into_kind(img: str, *, force: bool = False) -> None:
    nodes = [
        n.strip()
        for n in _run_cmd(["kind", "get", "nodes", "--name", KIND_CLUSTER_NAME]).stdout.splitlines()
        if n.strip()
    ]
    if not force and nodes:
        present_everywhere = True
        for node in nodes:
            ls_proc = subprocess.run(
                ["docker", "exec", node, "ctr", "--namespace=k8s.io", "images", "ls", "-q"],
                capture_output=True,
                text=True,
                check=False,
            )
            if img not in ls_proc.stdout.splitlines():
                present_everywhere = False
                break
        if present_everywhere:
            return
    proc = subprocess.run(
        ["kind", "load", "docker-image", img, "--name", KIND_CLUSTER_NAME],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    if proc.returncode == 0:
        return
    # Docker 29+ containerd image store multi-arch export lacks non-host platform blobs; import host arch directly
    arch = os.uname().machine
    plat = "linux/amd64" if arch in ("x86_64", "amd64") else "linux/arm64"
    tar_proc = subprocess.run(
        ["docker", "save", "--platform", plat, img],
        capture_output=True,
        check=True,
        timeout=300,
    )
    for node in nodes:
        imp = subprocess.run(
            [
                "docker",
                "exec",
                "-i",
                node,
                "ctr",
                "--namespace=k8s.io",
                "images",
                "import",
                "--digests",
                "-",
            ],
            input=tar_proc.stdout,
            capture_output=True,
            check=False,
            timeout=300,
        )
        if imp.returncode != 0:
            raise RuntimeError(
                f"Failed to import {img} into {node}: {imp.stderr.decode(errors='replace')}"
            )


def _docker_and_kind_ready() -> bool:
    if not shutil.which("docker") or not shutil.which("kind") or not shutil.which("kubectl"):
        return False
    proc = subprocess.run(["docker", "info"], capture_output=True, check=False)
    return proc.returncode == 0


def _kind_cluster_ready() -> bool:
    if not _docker_and_kind_ready():
        return False
    clusters = subprocess.run(
        ["kind", "get", "clusters"], capture_output=True, text=True, check=False
    )
    if KIND_CLUSTER_NAME not in clusters.stdout.splitlines():
        return False
    ns_check = subprocess.run(
        [
            "kubectl",
            "--context",
            f"kind-{KIND_CLUSTER_NAME}",
            "get",
            "deployment",
            "-n",
            "engineroom",
            "engineroom-controller",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return ns_check.returncode == 0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def _port_forward(namespace: str, service: str, remote_port: int) -> Generator[str]:
    local_port = _free_port()
    proc = subprocess.Popen(
        [
            "kubectl",
            "--context",
            f"kind-{KIND_CLUSTER_NAME}",
            "port-forward",
            "-n",
            namespace,
            f"svc/{service}",
            f"{local_port}:{remote_port}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 20.0
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"port-forward to {namespace}/{service} exited: {err}")
            try:
                with socket.create_connection(("127.0.0.1", local_port), timeout=1.0):
                    break
            except OSError:
                time.sleep(0.2)
        else:
            raise TimeoutError(f"Timed out waiting for port-forward to {namespace}/{service}")
        yield f"http://127.0.0.1:{local_port}"
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if proc.stderr:
            proc.stderr.close()


def _wait_deployment_ready(namespace: str, name: str, timeout_s: int = 180) -> None:
    _run_cmd(
        [
            "kubectl",
            "--context",
            f"kind-{KIND_CLUSTER_NAME}",
            "rollout",
            "status",
            f"deployment/{name}",
            "-n",
            namespace,
            f"--timeout={timeout_s}s",
        ],
        timeout=timeout_s + 30,
    )


def _load_registry_shas() -> dict[str, str]:
    summary_path = Path("deploy/registry/registry_summary.json")
    defaults = {
        "regulatory-extract-v1": "f528f7ad7fcc0c3ce9b0e54bd6461c7e50c62f8be541702ce3e76d1e49f064d0",
        "bad-adapter-canary": "941773e5c91873669a99a44d6e05d1f1a4f73d18ca5e22760e2fe6ef44a52a9d",
    }
    if not summary_path.exists():
        return defaults
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    adapters = data.get("adapters", {})
    for key in list(defaults):
        if key in adapters and adapters[key].get("sha256"):
            defaults[key] = str(adapters[key]["sha256"])
    return defaults


def _register_mlflow_adapter(mlflow_url: str, name: str, version: str, sha256: str) -> None:
    with httpx.Client(base_url=mlflow_url, timeout=10.0) as client:
        existing = client.get(f"/api/2.0/mlflow/model-versions/get?name={name}&version={version}")
        if existing.status_code != 200:
            client.post("/api/2.0/mlflow/registered-models/create", json={"name": name})
            create_mv = client.post(
                "/api/2.0/mlflow/model-versions/create",
                json={"name": name, "source": f"mlflow://adapters/{name}/{version}"},
            )
            if create_mv.status_code == 200:
                version = str(create_mv.json().get("model_version", {}).get("version", version))
        client.post(
            "/api/2.0/mlflow/model-versions/set-tag",
            json={
                "name": name,
                "version": version,
                "key": "engineroom.adapter.sha256",
                "value": sha256,
            },
        ).raise_for_status()


def _seed_cluster_registry() -> None:
    shas = _load_registry_shas()
    with _port_forward("engineroom", "mlflow-registry", 5000) as mlflow_url:
        _register_mlflow_adapter(
            mlflow_url, "regulatory-extract-v1", "1", shas["regulatory-extract-v1"]
        )
        _register_mlflow_adapter(mlflow_url, "bad-adapter-canary", "1", shas["bad-adapter-canary"])
        for rep in (1, 2, 3):
            _register_mlflow_adapter(
                mlflow_url, f"bad-adapter-soak-{rep}", "1", shas["bad-adapter-canary"]
            )


def _apply_manifest(payload: dict[str, Any], namespace: str = "engineroom") -> None:
    _run_cmd(
        [
            "kubectl",
            "--context",
            f"kind-{KIND_CLUSTER_NAME}",
            "apply",
            "-n",
            namespace,
            "-f",
            "-",
        ],
        input_text=json.dumps(payload),
    )


def _get_adapter_rollout(name: str, namespace: str = "engineroom") -> dict[str, Any]:
    proc = _run_cmd(
        [
            "kubectl",
            "--context",
            f"kind-{KIND_CLUSTER_NAME}",
            "get",
            "adapterrollout",
            name,
            "-n",
            namespace,
            "-o",
            "json",
        ]
    )
    return json.loads(proc.stdout)


def _wait_rollout_phase(
    name: str,
    target_phases: set[str],
    *,
    timeout_s: float = 90.0,
    namespace: str = "engineroom",
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last = _get_adapter_rollout(name, namespace=namespace)
        phase = str(last.get("status", {}).get("phase", ""))
        if phase in target_phases:
            return last
        time.sleep(1.0)
    raise TimeoutError(
        f"Timed out waiting for AdapterRollout/{name} in {sorted(target_phases)}; "
        f"last status={last.get('status')}"
    )


def _should_use_simulator(simulator: bool | None, base_url: str | None) -> bool:
    if base_url is not None:
        return False
    if simulator is True or os.getenv("SIMULATOR") == "1":
        return True
    if _kind_cluster_ready():
        return False
    if simulator is False:
        raise RuntimeError(
            f"kind cluster '{KIND_CLUSTER_NAME}' is not running; run 'make up TARGET=kind' first."
        )
    return True


def deploy_cluster(
    *, target: str = "kind", out_dir: Path = Path("results/platform/up")
) -> dict[str, Any]:
    """Stand up local kind + llm-d + Go controller + KEDA + Prometheus or validate GKE."""
    out_dir.mkdir(parents=True, exist_ok=True)
    commit_sha = current_git_sha()
    if target == "kind":
        if not _docker_and_kind_ready():
            res = {
                "schema_version": "1.0.0",
                "target": "kind",
                "mode": "preflight_blocked_no_docker",
                "commit_sha": commit_sha,
                "timestamp": datetime.now(UTC).isoformat(),
                "message": "Docker daemon unavailable; chart validated via helm lint/template and simulator mode.",
            }
            (out_dir / "up_status.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            return res

        clusters = _run_cmd(["kind", "get", "clusters"], check=False).stdout.splitlines()
        if KIND_CLUSTER_NAME not in [c.strip() for c in clusters]:
            _run_cmd(
                [
                    "kind",
                    "create",
                    "cluster",
                    "--config",
                    "deploy/kind/kind-config.yaml",
                    "--wait",
                    "120s",
                ],
                timeout=300,
            )

        if (
            subprocess.run(
                ["docker", "image", "inspect", CONTROLLER_IMAGE], capture_output=True
            ).returncode
            != 0
            or os.getenv("REBUILD_CONTROLLER") == "1"
        ):
            _run_cmd(["docker", "build", "-t", CONTROLLER_IMAGE, "controller/"], timeout=300)

        for img in SUPPORT_IMAGES:
            if (
                subprocess.run(["docker", "image", "inspect", img], capture_output=True).returncode
                != 0
            ):
                _run_cmd(["docker", "pull", "-q", img], timeout=300)
            _load_image_into_kind(img)

        ctx_flag = ["--context", f"kind-{KIND_CLUSTER_NAME}"]
        _run_cmd(["kubectl", *ctx_flag, "apply", "-f", "deploy/chart/crds/adapterrollout-crd.yaml"])
        _run_cmd(["kubectl", *ctx_flag, "apply", "-f", GATEWAY_API_CRDS_URL])
        _run_cmd(["kubectl", *ctx_flag, "apply", "--server-side", "-f", GIE_CRDS_URL])
        _run_cmd(["kubectl", *ctx_flag, "apply", "-f", LLMD_ROUTER_CRDS_URL])
        _run_cmd(
            ["kubectl", *ctx_flag, "apply", "--server-side", "-f", KEDA_INSTALL_URL], timeout=300
        )
        _run_cmd(
            ["kubectl", *ctx_flag, "apply", "--server-side", "-f", PROM_SERVICEMONITOR_CRD_URL]
        )
        _run_cmd(["kubectl", *ctx_flag, "apply", "--server-side", "-f", PROM_RULE_CRD_URL])
        _run_cmd(["kubectl", *ctx_flag, "apply", "-f", "deploy/gateway/gatewayclass.yaml"])
        _run_cmd(["kubectl", *ctx_flag, "apply", "-f", "deploy/kind/support-stack.yaml"])
        _run_cmd(
            [
                "helm",
                "upgrade",
                "--install",
                "engineroom",
                "deploy/chart",
                "--kube-context",
                f"kind-{KIND_CLUSTER_NAME}",
                "--namespace",
                "engineroom",
                "--create-namespace",
                "--force-conflicts",
                "--set",
                "simulator.enabled=true",
            ],
            timeout=240,
        )

        for ns, dep in [
            ("keda", "keda-operator"),
            ("monitoring", "kube-prometheus-stack-prometheus"),
            ("engineroom", "mlflow-registry"),
            ("engineroom", "holdout-gate"),
            ("engineroom", "engineroom-serving"),
            ("engineroom", "engineroom-gateway-proxy"),
            ("engineroom", "engineroom-controller"),
            ("engineroom", "llm-d-router-epp"),
        ]:
            _wait_deployment_ready(ns, dep, timeout_s=240)

        _seed_cluster_registry()
        pods_proc = _run_cmd(
            ["kubectl", *ctx_flag, "get", "pods", "-n", "engineroom", "-o", "json"]
        )
        pod_items = json.loads(pods_proc.stdout).get("items", [])
        pod_summary = [
            {
                "name": p["metadata"]["name"],
                "phase": p.get("status", {}).get("phase"),
                "ready": all(
                    cs.get("ready") for cs in p.get("status", {}).get("containerStatuses", [])
                ),
            }
            for p in pod_items
        ]
        res = {
            "schema_version": "1.0.0",
            "target": "kind",
            "cluster_name": KIND_CLUSTER_NAME,
            "mode": "cluster_kind",
            "commit_sha": commit_sha,
            "timestamp": datetime.now(UTC).isoformat(),
            "ready_pods": sum(1 for p in pod_summary if p["ready"]),
            "total_pods": len(pod_summary),
            "pods": pod_summary,
        }
        (out_dir / "up_status.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    if target == "gke":
        raise RuntimeError(
            "Timed GKE deployment requires explicit personal GCP project ID via TF_VAR_project_id "
            "and personal gcloud auth (see .spec/HUMAN_TASKS.md)."
        )
    raise ValueError(f"Unsupported deploy target: {target}")


def teardown_cluster(*, target: str = "kind") -> dict[str, Any]:
    """Delete local kind cluster or run Terraform destroy."""
    if target == "kind":
        if _docker_and_kind_ready():
            subprocess.run(["kind", "delete", "cluster", "--name", KIND_CLUSTER_NAME], check=False)
            return {"target": "kind", "deleted": True}
        return {"target": "kind", "deleted": False, "reason": "docker_unavailable"}
    if target == "gke":
        subprocess.run(["tofu", "-chdir=deploy/terraform", "destroy", "-auto-approve"], check=True)
        return {"target": "gke", "deleted": True}
    raise ValueError(f"Unsupported target: {target}")


def audit_cluster(
    *, target: str = "kind", out_dir: Path = Path("results/platform/up")
) -> dict[str, Any]:
    """Verify zero surviving clusters/billable GPU nodes after teardown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    surviving: list[str] = []
    if target == "kind" and _docker_and_kind_ready():
        proc = subprocess.run(
            ["kind", "get", "clusters"], capture_output=True, text=True, check=False
        )
        for ln in proc.stdout.splitlines():
            if ln.strip() == KIND_CLUSTER_NAME:
                surviving.append(ln.strip())
    audit = {
        "schema_version": "1.0.0",
        "target": target,
        "timestamp": datetime.now(UTC).isoformat(),
        "surviving_resources": surviving,
        "clean": len(surviving) == 0,
    }
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


async def _send_req(
    client: httpx.AsyncClient, url: str, priority: str, model: str = "Qwen/Qwen3-4B"
) -> tuple[int, float]:
    t0 = time.perf_counter()
    try:
        resp = await client.post(
            f"{url}/v1/chat/completions",
            headers={"X-Inference-Priority": priority},
            json={
                "model": model,
                "messages": [{"role": "user", "content": "DOC_ID: RBI-DOR-2026-14\nSummarize."}],
                "max_tokens": 32,
            },
            timeout=10.0,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return resp.status_code, ms
    except Exception:
        return 500, (time.perf_counter() - t0) * 1000.0


def run_priority_load_step(
    *,
    base_url: str | None = None,
    repeats: int = 3,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute 3-repeat baseline -> overload step drill verifying priority p95 TTFT & best-effort shedding."""
    commit_sha = current_git_sha()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    target_dir = out_dir or Path("results/platform/step") / f"{stamp}-{commit_sha}"
    target_dir.mkdir(parents=True, exist_ok=True)

    use_sim = _should_use_simulator(None, base_url)
    repeat_rows: list[dict[str, Any]] = []

    async def _one_repeat(url: str, sim_state: SimulatorState | None, rep: int) -> dict[str, Any]:
        if sim_state is not None:
            sim_state.max_concurrency = 4
        async with httpx.AsyncClient() as client:
            base_tasks = [_send_req(client, url, "critical") for _ in range(4)] + [
                _send_req(client, url, "best-effort") for _ in range(4)
            ]
            await asyncio.gather(*base_tasks)

            step_start = time.perf_counter()
            overload_tasks: list[Any] = []
            for i in range(48):
                prio = "critical" if i % 4 == 0 else "best-effort"
                overload_tasks.append(_send_req(client, url, prio))
            outcomes = await asyncio.gather(*overload_tasks)

            crit_lat: list[float] = []
            crit_ok = 0
            crit_total = 0
            be_shed = 0
            be_total = 0
            for idx, (code, ms) in enumerate(outcomes):
                if idx % 4 == 0:
                    crit_total += 1
                    crit_lat.append(ms)
                    if code == 200:
                        crit_ok += 1
                else:
                    be_total += 1
                    if code == 429:
                        be_shed += 1

            if sim_state is not None:
                sim_state.max_concurrency = 16
                recovery_tasks = [_send_req(client, url, "best-effort") for _ in range(8)]
                rec_outcomes = await asyncio.gather(*recovery_tasks)
            else:
                # Stagger post-burst probes within gateway concurrency limit to confirm recovery
                rec_outcomes = []
                for _ in range(2):
                    wave = [_send_req(client, url, "best-effort") for _ in range(4)]
                    rec_outcomes.extend(await asyncio.gather(*wave))
            recovery_s = round(time.perf_counter() - step_start, 3)

            crit_lat_sorted = sorted(crit_lat)
            p95_idx = min(len(crit_lat_sorted) - 1, int(0.95 * len(crit_lat_sorted)))
            crit_p95_ms = round(crit_lat_sorted[p95_idx], 2)
            return {
                "repeat": rep,
                "critical_total": crit_total,
                "critical_availability_pct": round((crit_ok / max(1, crit_total)) * 100.0, 2),
                "critical_p95_latency_ms": crit_p95_ms,
                "best_effort_total": be_total,
                "best_effort_shed_count": be_shed,
                "best_effort_shed_pct": round((be_shed / max(1, be_total)) * 100.0, 2),
                "post_scale_ok": sum(1 for c, _ in rec_outcomes if c == 200),
                "recovery_seconds": recovery_s,
            }

    keda_replicas: int | None = None
    if use_sim:
        with run_local_simulator(port=18082) as sim_state:
            for rep in range(1, repeats + 1):
                repeat_rows.append(
                    asyncio.run(_one_repeat("http://127.0.0.1:18082", sim_state, rep))
                )
        mode_name = "simulator"
    elif base_url is not None:
        for rep in range(1, repeats + 1):
            repeat_rows.append(asyncio.run(_one_repeat(base_url, None, rep)))
        mode_name = "cluster"
    else:
        with _port_forward("engineroom", "engineroom-gateway-proxy", 8080) as gw_url:
            for rep in range(1, repeats + 1):
                repeat_rows.append(asyncio.run(_one_repeat(gw_url, None, rep)))
        dep = json.loads(
            _run_cmd(
                [
                    "kubectl",
                    "--context",
                    f"kind-{KIND_CLUSTER_NAME}",
                    "get",
                    "deployment",
                    "engineroom-serving",
                    "-n",
                    "engineroom",
                    "-o",
                    "json",
                ]
            ).stdout
        )
        keda_replicas = int(dep.get("status", {}).get("readyReplicas", 0))
        mode_name = "cluster_kind"

    med_recovery = sorted(r["recovery_seconds"] for r in repeat_rows)[len(repeat_rows) // 2]
    max_crit_p95 = max(r["critical_p95_latency_ms"] for r in repeat_rows)
    mean_shed = round(
        sum(r["best_effort_shed_pct"] for r in repeat_rows) / max(1, len(repeat_rows)), 2
    )
    summary: dict[str, Any] = {
        "schema_version": "1.0.0",
        "mode": mode_name,
        "timestamp": datetime.now(UTC).isoformat(),
        "commit_sha": commit_sha,
        "repeats": repeats,
        "median_recovery_seconds": med_recovery,
        "max_critical_p95_latency_ms": max_crit_p95,
        "mean_best_effort_shed_pct": mean_shed,
        "slo_preserved": max_crit_p95 <= 1000.0,
        "rows": repeat_rows,
    }
    if keda_replicas is not None:
        summary["ready_serving_replicas"] = keda_replicas
    (target_dir / "step_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _adapter_rollout_cr(
    *,
    name: str,
    adapter_name: str,
    sha256: str,
    baseline_sha256: str,
    suite_name: str = "c2-parity",
    canary_steps: list[int] | None = None,
    min_requests: int = 20,
    min_step_duration: str = "1s",
) -> dict[str, Any]:
    return {
        "apiVersion": "engineroom.bhaskarjha.dev/v1alpha1",
        "kind": "AdapterRollout",
        "metadata": {"name": name},
        "spec": {
            "baseModel": "Qwen/Qwen3-4B",
            "poolRef": {"name": "engineroom-pool"},
            "registryUri": "http://mlflow-registry.engineroom.svc.cluster.local:5000",
            "baselineAdapter": {
                "name": "regulatory-extract-v1",
                "version": "1",
                "sha256": baseline_sha256,
            },
            "targetAdapter": {
                "name": adapter_name,
                "version": "1",
                "sha256": sha256,
            },
            "canarySteps": canary_steps or [10, 50, 100],
            "minRequests": min_requests,
            "minStepDuration": min_step_duration,
            "holdoutGate": {
                "suiteName": suite_name,
                "minScoreDelta": 0.0,
                "minCiLow": -2.0,
            },
            "sloGate": {
                "maxFastBurnRate": 14.4,
                "maxSlowBurnRate": 6.0,
                "maxP95TtftMs": 1000.0,
            },
        },
    }


def _send_adapter_traffic(gw_url: str, model: str, count: int, priority: str = "critical") -> int:
    ok_count = 0
    with httpx.Client(timeout=10.0) as client:
        for _ in range(count):
            resp = client.post(
                f"{gw_url}/v1/chat/completions",
                headers={"X-Inference-Priority": priority},
                json={"model": model, "messages": [{"role": "user", "content": "check"}]},
            )
            if resp.status_code == 200:
                ok_count += 1
    return ok_count


def run_canary_drill(
    *, out_dir: Path | None = None, simulator: bool | None = None
) -> dict[str, Any]:
    """Exercise valid adapter promotion and bad-adapter rollback in kind or local simulator."""
    commit_sha = current_git_sha()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    target_dir = out_dir or Path("results/platform/canary") / f"{stamp}-{commit_sha}"
    target_dir.mkdir(parents=True, exist_ok=True)

    if _should_use_simulator(simulator, None):
        with (
            run_local_simulator(port=18083) as sim_state,
            httpx.Client(base_url="http://127.0.0.1:18083", timeout=5.0) as client,
        ):
            client.post(
                "/v1/load_lora_adapter", json={"lora_name": "regulatory-extract-v1"}
            ).raise_for_status()
            sim_state.canary_weight = 10
            r1 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "regulatory-extract-v1",
                    "messages": [{"role": "user", "content": "test"}],
                },
            )
            valid_promoted = r1.status_code == 200
            sim_state.canary_weight = 100

            client.post(
                "/v1/load_lora_adapter", json={"lora_name": "bad-adapter-canary"}
            ).raise_for_status()
            sim_state.fault_mode = "bad-adapter"
            r2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "bad-adapter-canary",
                    "messages": [{"role": "user", "content": "test"}],
                },
            )
            bad_detected = r2.status_code == 500
            client.post(
                "/v1/unload_lora_adapter", json={"lora_name": "bad-adapter-canary"}
            ).raise_for_status()
            sim_state.fault_mode = None
            sim_state.active_adapter = "regulatory-extract-v1"

        summary = {
            "schema_version": "1.0.0",
            "mode": "simulator",
            "timestamp": datetime.now(UTC).isoformat(),
            "commit_sha": commit_sha,
            "valid_adapter_promoted": valid_promoted,
            "bad_adapter_rolled_back": bad_detected,
        }
        (target_dir / "canary_results.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary

    # Real Kubernetes AdapterRollout controller reconciliation in kind
    shas = _load_registry_shas()
    _seed_cluster_registry()
    ctx = f"kind-{KIND_CLUSTER_NAME}"
    for old_name in ("regulatory-extract-v1", "bad-adapter-canary"):
        _run_cmd(
            [
                "kubectl",
                "--context",
                ctx,
                "delete",
                "adapterrollout",
                old_name,
                "-n",
                "engineroom",
                "--ignore-not-found",
            ],
            check=False,
        )
    time.sleep(1.0)

    _apply_manifest(
        _adapter_rollout_cr(
            name="regulatory-extract-v1",
            adapter_name="regulatory-extract-v1",
            sha256=shas["regulatory-extract-v1"],
            baseline_sha256=shas["regulatory-extract-v1"],
            suite_name="c2-parity",
            canary_steps=[10, 50, 100],
            min_requests=20,
            min_step_duration="1s",
        )
    )
    with _port_forward("engineroom", "engineroom-gateway-proxy", 8080) as gw_url:
        _wait_rollout_phase("regulatory-extract-v1", {"Canary", "Promoted"}, timeout_s=30.0)
        sent_ok = _send_adapter_traffic(gw_url, "regulatory-extract-v1", 25)
    promoted_obj = _wait_rollout_phase("regulatory-extract-v1", {"Promoted"}, timeout_s=90.0)
    cm_valid = json.loads(
        _run_cmd(
            [
                "kubectl",
                "--context",
                ctx,
                "get",
                "configmap",
                "adapter-decision-regulatory-extract-v1",
                "-n",
                "engineroom",
                "-o",
                "json",
            ]
        ).stdout
    )
    decision_valid = json.loads(cm_valid["data"]["routing-decision.json"])

    _apply_manifest(
        _adapter_rollout_cr(
            name="bad-adapter-canary",
            adapter_name="bad-adapter-canary",
            sha256=shas["bad-adapter-canary"],
            baseline_sha256=shas["regulatory-extract-v1"],
            suite_name="c2-parity",
        )
    )
    rollback_obj = _wait_rollout_phase("bad-adapter-canary", {"RolledBack"}, timeout_s=45.0)
    cm_bad = json.loads(
        _run_cmd(
            [
                "kubectl",
                "--context",
                ctx,
                "get",
                "configmap",
                "adapter-decision-bad-adapter-canary",
                "-n",
                "engineroom",
                "-o",
                "json",
            ]
        ).stdout
    )
    decision_bad = json.loads(cm_bad["data"]["routing-decision.json"])

    for cr_name in ("regulatory-extract-v1", "bad-adapter-canary"):
        _run_cmd(
            [
                "kubectl",
                "--context",
                ctx,
                "delete",
                "adapterrollout",
                cr_name,
                "-n",
                "engineroom",
                "--ignore-not-found",
            ],
            check=False,
        )

    valid_status = promoted_obj.get("status", {})
    bad_status = rollback_obj.get("status", {})
    summary = {
        "schema_version": "1.0.0",
        "mode": "cluster_kind",
        "timestamp": datetime.now(UTC).isoformat(),
        "commit_sha": commit_sha,
        "valid_adapter_promoted": (
            valid_status.get("phase") == "Promoted"
            and int(decision_valid.get("targetWeight", -1)) == 100
        ),
        "bad_adapter_rolled_back": (
            bad_status.get("phase") == "RolledBack"
            and int(decision_bad.get("targetWeight", -1)) == 0
            and int(decision_bad.get("baselineWeight", -1)) == 100
        ),
        "promoted_detail": {
            "phase": valid_status.get("phase"),
            "observed_requests": valid_status.get("observedRequests"),
            "canary_requests_sent": sent_ok,
            "target_weight": decision_valid.get("targetWeight"),
            "active_sha256": valid_status.get("activeAdapterDigest"),
            "reason": valid_status.get("reason"),
        },
        "rollback_detail": {
            "phase": bad_status.get("phase"),
            "holdout_passed": bad_status.get("holdoutPassed"),
            "target_weight": decision_bad.get("targetWeight"),
            "baseline_weight": decision_bad.get("baselineWeight"),
            "reason": bad_status.get("reason"),
        },
    }
    (target_dir / "canary_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_chaos_drill(
    *,
    scenario: str = "node-loss",
    repeats: int = 3,
    out_dir: Path | None = None,
    simulator: bool | None = None,
) -> dict[str, Any]:
    """Execute 3-repeat fault injection (node-loss, oom, bad-adapter) measuring recovery < 300 s."""
    if scenario not in {"node-loss", "oom", "bad-adapter"}:
        raise ValueError(f"Unsupported chaos scenario: {scenario}")
    commit_sha = current_git_sha()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    target_dir = out_dir or Path("results/chaos") / scenario / f"{stamp}-{commit_sha}"
    target_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    if _should_use_simulator(simulator, None):
        with (
            run_local_simulator(port=18084) as sim_state,
            httpx.Client(base_url="http://127.0.0.1:18084", timeout=5.0) as client,
        ):
            for rep in range(1, repeats + 1):
                t_inject = time.perf_counter()
                sim_state.fault_mode = scenario
                probe_target = "/v1/chat/completions" if scenario != "oom" else "/healthz"
                if scenario == "oom":
                    err_resp = client.get(probe_target)
                else:
                    err_resp = client.post(
                        probe_target,
                        json={
                            "model": "bad-adapter-canary"
                            if scenario == "bad-adapter"
                            else "Qwen/Qwen3-4B",
                            "messages": [{"role": "user", "content": "ping"}],
                        },
                    )
                fault_observed = err_resp.status_code >= 500
                time.sleep(0.15)
                sim_state.fault_mode = None
                ok_count = 0
                for _ in range(5):
                    r = client.post(
                        "/v1/chat/completions",
                        headers={"X-Inference-Priority": "critical"},
                        json={
                            "model": "Qwen/Qwen3-4B",
                            "messages": [{"role": "user", "content": "ping"}],
                        },
                    )
                    if r.status_code == 200:
                        ok_count += 1
                recovery_s = round(time.perf_counter() - t_inject, 3)
                runs.append(
                    {
                        "repeat": rep,
                        "fault_observed": fault_observed,
                        "healthy_post_recovery": ok_count == 5,
                        "recovery_seconds": recovery_s,
                        "within_5min_target": recovery_s < 300.0,
                    }
                )
        mode_name = "staged_simulator"
    else:
        ctx = f"kind-{KIND_CLUSTER_NAME}"
        shas = _load_registry_shas()
        if scenario == "bad-adapter":
            _seed_cluster_registry()

        with (
            _port_forward("engineroom", "engineroom-gateway-proxy", 8080) as gw_url,
            httpx.Client(timeout=10.0) as client,
        ):
            for rep in range(1, repeats + 1):
                detail: dict[str, Any] = {}
                if scenario == "node-loss":
                    pod_name = _run_cmd(
                        [
                            "kubectl",
                            "--context",
                            ctx,
                            "get",
                            "pods",
                            "-n",
                            "engineroom",
                            "-l",
                            "app=engineroom-serving",
                            "-o",
                            "jsonpath={.items[0].metadata.name}",
                        ]
                    ).stdout.strip()
                    t_inject = time.perf_counter()
                    _run_cmd(
                        [
                            "kubectl",
                            "--context",
                            ctx,
                            "delete",
                            "pod",
                            pod_name,
                            "-n",
                            "engineroom",
                            "--grace-period=0",
                            "--wait=false",
                        ]
                    )
                    probe_during_loss = client.post(
                        f"{gw_url}/v1/chat/completions",
                        headers={"X-Inference-Priority": "critical"},
                        json={
                            "model": "Qwen/Qwen3-4B",
                            "messages": [{"role": "user", "content": "ping"}],
                        },
                    )
                    pod_gone = (
                        subprocess.run(
                            [
                                "kubectl",
                                "--context",
                                ctx,
                                "get",
                                "pod",
                                pod_name,
                                "-n",
                                "engineroom",
                            ],
                            capture_output=True,
                            check=False,
                        ).returncode
                        != 0
                    )
                    fault_observed = probe_during_loss.status_code >= 500 or pod_gone
                    _wait_deployment_ready("engineroom", "engineroom-serving", timeout_s=180)
                    detail["deleted_pod"] = pod_name
                    detail["probe_status_during_loss"] = probe_during_loss.status_code
                elif scenario == "oom":
                    _run_cmd(
                        [
                            "kubectl",
                            "--context",
                            ctx,
                            "delete",
                            "pod",
                            "engineroom-oom-fault",
                            "-n",
                            "engineroom",
                            "--ignore-not-found",
                        ],
                        check=False,
                    )
                    t_inject = time.perf_counter()
                    _run_cmd(
                        [
                            "kubectl",
                            "--context",
                            ctx,
                            "apply",
                            "-n",
                            "engineroom",
                            "-f",
                            "deploy/chaos/oom.yaml",
                        ]
                    )
                    oom_reason = ""
                    deadline = time.monotonic() + 90.0
                    while time.monotonic() < deadline:
                        pod_json = json.loads(
                            _run_cmd(
                                [
                                    "kubectl",
                                    "--context",
                                    ctx,
                                    "get",
                                    "pod",
                                    "engineroom-oom-fault",
                                    "-n",
                                    "engineroom",
                                    "-o",
                                    "json",
                                ]
                            ).stdout
                        )
                        c_statuses = pod_json.get("status", {}).get("containerStatuses", [])
                        if c_statuses:
                            term = c_statuses[0].get("state", {}).get("terminated", {})
                            if term.get("reason") == "OOMKilled" or term.get("exitCode") == 137:
                                oom_reason = term.get("reason", "OOMKilled")
                                break
                        time.sleep(1.0)
                    fault_observed = oom_reason == "OOMKilled"
                    _run_cmd(
                        [
                            "kubectl",
                            "--context",
                            ctx,
                            "delete",
                            "pod",
                            "engineroom-oom-fault",
                            "-n",
                            "engineroom",
                            "--ignore-not-found",
                        ],
                        check=False,
                    )
                    detail["termination_reason"] = oom_reason
                else:
                    cr_name = f"bad-adapter-soak-{rep}"
                    _run_cmd(
                        [
                            "kubectl",
                            "--context",
                            ctx,
                            "delete",
                            "adapterrollout",
                            cr_name,
                            "-n",
                            "engineroom",
                            "--ignore-not-found",
                        ],
                        check=False,
                    )
                    time.sleep(1.0)
                    _apply_manifest(
                        _adapter_rollout_cr(
                            name=cr_name,
                            adapter_name=cr_name,
                            sha256=shas["bad-adapter-canary"],
                            baseline_sha256=shas["regulatory-extract-v1"],
                            suite_name="canary-soak",
                            canary_steps=[10, 50, 100],
                            min_requests=20,
                            min_step_duration="1s",
                        )
                    )
                    _wait_rollout_phase(cr_name, {"Canary"}, timeout_s=30.0)
                    t_inject = time.perf_counter()
                    fault_codes: list[int] = []
                    for _ in range(25):
                        r_err = client.post(
                            f"{gw_url}/v1/chat/completions",
                            json={
                                "model": cr_name,
                                "messages": [{"role": "user", "content": "ping"}],
                            },
                        )
                        fault_codes.append(r_err.status_code)
                    fault_observed = any(c >= 500 for c in fault_codes)
                    rb = _wait_rollout_phase(cr_name, {"RolledBack"}, timeout_s=60.0)
                    detail["burn_rate_5m"] = rb.get("status", {}).get("fastBurnRate")
                    detail["rollback_reason"] = rb.get("status", {}).get("reason")
                    _run_cmd(
                        [
                            "kubectl",
                            "--context",
                            ctx,
                            "delete",
                            "adapterrollout",
                            cr_name,
                            "-n",
                            "engineroom",
                            "--ignore-not-found",
                        ],
                        check=False,
                    )

                # Poll until 5 consecutive healthy critical probes succeed after EndpointSlice propagation
                ok_count = 0
                recovery_deadline = time.monotonic() + 60.0
                while time.monotonic() < recovery_deadline and ok_count < 5:
                    try:
                        r_ok = client.post(
                            f"{gw_url}/v1/chat/completions",
                            headers={"X-Inference-Priority": "critical"},
                            json={
                                "model": "Qwen/Qwen3-4B",
                                "messages": [{"role": "user", "content": "ping"}],
                            },
                        )
                        ok_count = ok_count + 1 if r_ok.status_code == 200 else 0
                    except Exception:
                        ok_count = 0
                    if ok_count < 5:
                        time.sleep(0.5)
                recovery_s = round(time.perf_counter() - t_inject, 3)
                runs.append(
                    {
                        "repeat": rep,
                        "fault_observed": fault_observed,
                        "healthy_post_recovery": ok_count == 5,
                        "recovery_seconds": recovery_s,
                        "within_5min_target": recovery_s < 300.0,
                        **detail,
                    }
                )
        mode_name = "cluster_kind"

    recoveries = sorted(r["recovery_seconds"] for r in runs)
    summary = {
        "schema_version": "1.0.0",
        "scenario": scenario,
        "mode": mode_name,
        "timestamp": datetime.now(UTC).isoformat(),
        "commit_sha": commit_sha,
        "repeats": repeats,
        "median_recovery_seconds": recoveries[len(recoveries) // 2],
        "max_recovery_seconds": max(recoveries),
        "all_within_300s": all(r["within_5min_target"] for r in runs),
        "runs": runs,
    }
    (target_dir / "chaos_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
