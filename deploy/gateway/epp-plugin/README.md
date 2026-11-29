# Optional Layer-2 Endpoint Picker Plugin Prototype

This standalone Go module implements an unmerged Layer-2 Endpoint Picker (`Filter` + `Scorer`) prototype kept strictly separate from `controller/` so the `AdapterRollout` control plane remains decision-only.

- **`PriorityLoadShedFilter`**: Enforces priority-tier queue and KV-cache admission gates (`best-effort` requests shed early under load pressure while `critical` priority requests stay admitted) alongside LoRA adapter residency filtering.
- **`AdapterPrefixScorer`**: Scores ready endpoints using normalized `[0, 1]` prefix-cache affinity, spare KV headroom, and queue slack.
- **Status**: Local standalone Go prototype verified via `go vet ./...` and `go test -race ./...`; not claimed as an upstream merged plugin unless separately submitted and merged upstream.
