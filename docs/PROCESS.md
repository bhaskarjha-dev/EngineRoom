# Engineering Process

EngineRoom follows specification-first, ADR-documented, and test-gated engineering across incremental stages.

## Development Workflow

1. **Specifications, Contracts, and ADRs First:**
   - Cross-project interface contracts live under `contracts/` (`C1` corpus manifest, `C2` dataset/results schemas, `C5` custom SDK router config, `C6` sanitized OTel trace fixture, `C7` deployment contract, `C8` evidence schema).
   - Architecture Decision Records (`docs/adr/0001` through `0006`) lock base-model selection, local Ada 12 GB vs single 1-hour L4 compute boundaries, decision-only Go controller separation, `GuideLLM 0.8.1` trace-replay SLO rules, custom `llm.py` / OTel instrumentation, and OpenTofu GKE Standard/Autopilot parity before running benchmarks or infrastructure tests.

2. **Hand-Authored Control-Plane and Scoring Cores:**
   - `controller/internal/controller/adapterrollout_controller.go` implements the `AdapterRollout` state machine (`Pending` through `Validating`, `Canary`, and `Promoted` or `RolledBack`) with explicit registry SHA-256 verification, Holdout gate checks, Sloth burn-rate limits, `minRequests`/`minStepDuration` guards, and owner-referenced gateway `ConfigMap` synchronization without proxy routing logic.
   - `src/engineroom/eval/scorer.py` implements strict Pydantic JSON-schema validation and 10,000-resample paired bootstrap confidence intervals (`BF16` vs `FP8` and `AWQ W4A16`).
   - `src/engineroom/llm.py` and `src/engineroom/telemetry.py` keep model routing and OTel GenAI semantic convention mapping self-contained without third-party proxy or external trace SaaS dependencies.
   - Manual Go verification walkthrough (45-minute offline `AdapterRollout` implementation check): `[PENDING_HUMAN_LOG]`

3. **Automated Verification and Hygiene Gates:**
   - `scripts/check_hygiene.py` enforces git exclusion rules, zero oversized binaries or weights, clean prose style, and dependency allowlists.
   - CI validates Ruff lint/format, `pyrefly`, `pytest` unit/contract/property suites, `golangci-lint`, `go vet`, `controller-runtime` `envtest`, `OpenTofu` `fmt`/`validate`/`test`, `Helm 4` lint/template, `kind` + `llm-d-inference-sim`, `Gitleaks`, and `zizmor`.

4. **Reproducible Evidence Compilation (`C8`):**
   - `evidence.json`, `docs/figures/*.svg`, and the `README.md` evidence table compile deterministically from executed artifacts under `results/` via `make report && make evidence`, alongside `ncu` kernel counters and `nsys` CUDA Graph timeline captures (`results/roofline/`), keeping local measured rows (`V1`) cleanly separated from pending external cloud runs.
