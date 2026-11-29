# Kubernetes Chaos & Failover Drill Postmortem

- **Drill Type:** Live 2-node `kind` Kubernetes fault injection (`node-loss`, `oom`, `bad-adapter`)
- **Scope:** Full platform validation with `engineroom-controller:0.1.0`, `llm-d-router-endpoint-picker:v1.0.0`, `llm-d-inference-sim:v1.2.0`, `MLflow 3.18.0`, `KEDA 2.21.1`, and `Prometheus v3.5.0` (`SIMULATOR=0 make chaos`)
- **Target Recovery Budget:** Less than 300 seconds (5 minutes) from fault injection to healthy SLO window

## Measured Cluster Recovery Results (3 Repeats Each)

1. **Pod / Node Loss (`node-loss`):**
   - **Fault:** Deleted active `engineroom-serving` replica (`kubectl delete pod ... --grace-period=0 --wait=false`). Repeat 1 hit HTTP `503` during EndpointSlice update; repeats 2 and 3 stayed `200 OK` on the surviving second replica.
   - **Recovery:** Deployment rolled back to 2/2 Ready replicas and passed 5 consecutive healthy gateway probes in **median `9.88 s`** (**max `9.93 s`**).
2. **Container OOMKill (`oom`):**
   - **Fault:** Applied `deploy/chaos/oom.yaml` (`32 MiB` memory limit allocating `256 MiB`). Kubernetes kernel cgroups terminated the container with real `OOMKilled` (`exitCode 137`) across all 3 repeats.
   - **Recovery:** Clean cleanup and 5/5 healthy gateway probes verified in **median `4.73 s`** (**max `5.16 s`**).
3. **Degraded LoRA Canary Burn-Rate Rollback (`bad-adapter`):**
   - **Fault:** Admitted `bad-adapter-soak-*` into `Canary` (`10%`) via `AdapterRollout`, then injected 25 failing adapter calls (`HTTP 500`) scraped by Prometheus every `2 s`, driving `engineroom:slo_burn_rate_5m = 100.0` (breaching `maxFastBurnRate = 14.4`).
   - **Remediation:** Real Go `engineroom-controller` Pod reconciled `Canary` to `RolledBack` (`targetWeight = 0%`, `baselineWeight = 100%`) and updated the routing decision `ConfigMap`.
   - **Recovery:** Controller rollback plus 5/5 healthy baseline probes completed in **median `17.85 s`** (**max `18.09 s`**).

## Blameless Action Items

1. Keep `minRequests` and `minStepDuration` guards active on `AdapterRollout` so noisy low-sample canary intervals neither silently promote nor flap.
2. Pair `--backend-store-uri sqlite:////tmp/mlflow.db` with explicit `--allowed-hosts` on internal MLflow tracking servers so non-root cluster pods accept in-cluster Service DNS requests while rejecting arbitrary Host headers.
3. Re-run `make up TARGET=kind`, `make step-test`, `make canary`, `make chaos`, `make down TARGET=kind`, and `make audit TARGET=kind` before tagged releases.
