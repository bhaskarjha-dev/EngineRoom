# EngineRoom Architecture

EngineRoom is split into two tightly linked planes: a reproducible single-GPU serving study (`bench/`, `quantize/`, `eval/`) and a Kubernetes multi-LoRA platform (`controller/`, `deploy/`).

```mermaid
flowchart LR
    subgraph Study["Single-GPU Serving Study (RTX 3500 Ada 12 GB + 24 GB L4 Confirmation)"]
        CFG["bench/configs/*.yaml"] --> RUN["bench/runner.py"]
        DATA["bench/workloads/*.jsonl"] --> GL["GuideLLM 0.8.1 + vllm bench serve"]
        RUN --> ENG["vLLM 0.34.0 / SGLang 0.5.23"]
        GL --> ENG
        Q["quantize/ (llm-compressor FP8 & AWQ W4A16 + PEFT LoRA)"] --> ENG
        ENG --> RES["results/study, ablations, roofline, cost"]
        ENG --> EVAL["eval/ (500-item extraction + 10k bootstrap CI)"]
    end

    subgraph Platform["Kubernetes Multi-LoRA Platform (InferencePool + llm-d + Go Controller)"]
        LOAD["Priority Load & Trace Replay"] --> GW["Gateway API InferencePool v1 + llm-d 1.0 EPP"]
        GW --> POD["vLLM Multi-LoRA Pods / llm-d-inference-sim"]
        POD --> PROM["Prometheus + Sloth Burn-Rate Rules + Grafana"]
        PROM --> KEDA["KEDA ScaledObject (vllm:num_requests_waiting)"]
        KEDA --> POD
        REG["MLflow 3.18 Adapter Registry"] --> CTRL["Decision-Only Go AdapterRollout Controller"]
        EVAL --> CTRL
        PROM --> CTRL
        CTRL -->|"Status + ConfigMap + Target Annotations"| GW
    end

    RES & EVAL & PROM --> C8["evidence.json + README.md"]
```

## Control-Plane vs Data-Plane Separation

- **Data plane (`InferencePool` + `llm-d 1.0`):** Handles request classification (`critical` vs `best-effort`), KV-cache and queue-aware endpoint picking (`deploy/gateway/`, plus an unmerged standalone Go `PriorityLoadShedFilter` and `AdapterPrefixScorer` prototype in `deploy/gateway/epp-plugin/`), traffic splitting across active adapters, and overload shedding (`deploy/profiles/priority-load-step.yaml`).
- **Control plane (`AdapterRollout` in Go):** Watches `AdapterRollout` custom resources (`engineroom.bhaskarjha.dev/v1alpha1`), resolves immutable adapter SHA-256 digests from MLflow (`3.18.0`), evaluates the extraction evaluation gate and Sloth/Prometheus recording rules (`deploy/slo/engineroom-recording-rules.yaml`, `engineroom:slo_burn_rate_5m`, `engineroom:slo_burn_rate_30m`, `engineroom:ttft_p95_ms`, `engineroom:adapter_requests_total`), enforces `minRequests` and `minStepDuration`, and writes target adapter weights and rollout phase state (`Pending`, `Validating`, `Canary`, `Promoted`, `RolledBack`, `Failed`) without proxying traffic in Go.
- **Chaos & Verification (`deploy/chaos/`):** Validates real `kind` 2-node cluster lifecycle, `OOMKilled` container cgroup enforcement, replica deletion recovery, and live Prometheus burn-rate canary rollback under `SIMULATOR=0`.
