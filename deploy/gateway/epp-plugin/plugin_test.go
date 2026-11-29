package eppplugin

import (
	"context"
	"errors"
	"testing"
)

func TestPriorityLoadShedFilter(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	filter := NewPriorityLoadShedFilter(DefaultFilterConfig())

	pods := []EndpointMetrics{
		{
			PodName:         "vllm-0",
			Ready:           true,
			WaitingQueue:    12,
			KVCacheUsagePct: 82.0,
			LoadedAdapters:  []string{"regulatory-extract-v1"},
			WarmPrefixHash:  "hash-abc",
		},
		{
			PodName:         "vllm-1",
			Ready:           false,
			WaitingQueue:    0,
			KVCacheUsagePct: 10.0,
			LoadedAdapters:  []string{"regulatory-extract-v1"},
		},
		{
			PodName:         "vllm-2",
			Ready:           true,
			WaitingQueue:    2,
			KVCacheUsagePct: 45.0,
			LoadedAdapters:  []string{"other-adapter"},
		},
	}

	// Best-effort request sheds vllm-0 (saturated) and excludes vllm-1 (not ready) & vllm-2 (missing adapter).
	_, err := filter.Filter(ctx, InferenceRequest{
		RequestID: "be-1",
		AdapterID: "regulatory-extract-v1",
		Priority:  PriorityBestEffort,
	}, pods)
	if !errors.Is(err, ErrNoEligibleEndpoints) {
		t.Fatalf("expected ErrNoEligibleEndpoints for best-effort under saturation, got %v", err)
	}

	// Critical request stays admitted on ready vllm-0 below critical ceiling.
	eligible, err := filter.Filter(ctx, InferenceRequest{
		RequestID: "crit-1",
		AdapterID: "regulatory-extract-v1",
		Priority:  PriorityCritical,
	}, pods)
	if err != nil {
		t.Fatalf("critical request unexpectedly failed filter: %v", err)
	}
	if len(eligible) != 1 || eligible[0].PodName != "vllm-0" {
		t.Fatalf("expected only vllm-0 for critical request, got %+v", eligible)
	}
}

func TestPickEndpointPrefersWarmPrefixAndSlack(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	filter := NewPriorityLoadShedFilter(DefaultFilterConfig())
	scorer := NewAdapterPrefixScorer(DefaultScorerWeights())

	pods := []EndpointMetrics{
		{
			PodName:         "vllm-cold",
			Ready:           true,
			WaitingQueue:    4,
			KVCacheUsagePct: 35.0,
			LoadedAdapters:  []string{"regulatory-extract-v1"},
			WarmPrefixHash:  "different-hash",
		},
		{
			PodName:         "vllm-warm",
			Ready:           true,
			WaitingQueue:    2,
			KVCacheUsagePct: 40.0,
			LoadedAdapters:  []string{"regulatory-extract-v1"},
			WarmPrefixHash:  "citeright-prefix-01",
		},
	}

	picked, err := PickEndpoint(ctx, filter, scorer, InferenceRequest{
		RequestID:  "req-warm",
		AdapterID:  "regulatory-extract-v1",
		Priority:   PriorityCritical,
		PrefixHash: "citeright-prefix-01",
	}, pods)
	if err != nil {
		t.Fatalf("unexpected picker error: %v", err)
	}
	if picked.Endpoint.PodName != "vllm-warm" {
		t.Fatalf("expected warm-prefix pod vllm-warm, got %s", picked.Endpoint.PodName)
	}
	if picked.Score <= 0.7 {
		t.Fatalf("expected composite score > 0.7 for warm-prefix pod, got %.4f", picked.Score)
	}
}
