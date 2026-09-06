# Staged Chaos Failover Drill Postmortem

- **Drill Type:** Staged simulator fault injection (`node-loss`, `oom`, `bad-adapter`)
- **Scope:** Local control-plane and gateway simulator validation (`make chaos`)
- **Target Recovery Budget:** Less than 300 seconds (5 minutes) from fault injection to healthy SLO window

## Timeline Summary

1. **T+0.0 s (Injection):** Fault injected cleanly (`503` drain for `node-loss`, `/healthz` `503` for `oom`, or `500` schema error spike for `bad-adapter-canary`).
2. **T+0.15 s (Detection and Remediation):**
   - For `node-loss` and `oom`, gateway endpoint health checks drop the degraded endpoint from active `InferencePool` rotation and route `critical` traffic to surviving replicas.
   - For `bad-adapter`, `AdapterRollout` observes the burn-rate / Holdout gate breach, sets `Phase=RolledBack`, shifts weight back to `baseline-extract`, and unloads the degraded adapter.
3. **Recovery Verification:** All three staged scenarios recovered within the 300-second target across 3 repeats (see `results/chaos/<scenario>/` for exact timestamps and recovery seconds).

## Blameless Action Items

1. Keep `minRequests` and `minStepDuration` guards active on `AdapterRollout` so noisy low-sample canary intervals neither silently promote nor flap.
2. Enforce `VLLM_ALLOW_RUNTIME_LORA_UPDATING=true` only inside cluster-internal endpoints authenticated to the controller and MLflow digest registry.
3. Run the live `kind` cluster chaos drill (`make up TARGET=kind && make chaos`) in Docker-enabled CI and timed cloud verification before production rollout.
