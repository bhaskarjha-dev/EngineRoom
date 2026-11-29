// Package eppplugin prototypes an unmerged Layer-2 Gateway API Inference Extension
// Endpoint Picker (EPP) Filter + Scorer plugin tailored for EngineRoom multi-LoRA
// priority shedding and prefix-cache-aware endpoint selection.
package eppplugin

import (
	"context"
	"errors"
	"math"
	"sort"
)

const (
	// PriorityCritical matches InferenceObjective priority for tier-1 regulatory extraction.
	PriorityCritical = 100
	// PriorityBestEffort matches lower-priority background batch traffic.
	PriorityBestEffort = 10
)

var (
	// ErrNoEligibleEndpoints is returned when priority shedding or adapter constraints eliminate all pods.
	ErrNoEligibleEndpoints = errors.New("no eligible inference endpoints satisfy request filter")
)

// InferenceRequest describes routing-relevant attributes extracted at the EPP boundary.
type InferenceRequest struct {
	RequestID       string
	Model           string
	AdapterID       string
	Priority        int
	PrefixHash      string
	EstimatedTokens int
}

// EndpointMetrics captures live queue, KV-cache, adapter residency, and prefix affinity per pod.
type EndpointMetrics struct {
	PodName         string
	Ready           bool
	WaitingQueue    int
	RunningBatch    int
	KVCacheUsagePct float64
	LoadedAdapters  []string
	WarmPrefixHash  string
}

// FilterConfig configures saturation admission thresholds per request priority class.
type FilterConfig struct {
	MaxWaitingBestEffort int
	MaxWaitingCritical   int
	MaxKVBestEffortPct   float64
	MaxKVCriticalPct     float64
}

// DefaultFilterConfig returns production-aligned priority shedding thresholds.
func DefaultFilterConfig() FilterConfig {
	return FilterConfig{
		MaxWaitingBestEffort: 6,
		MaxWaitingCritical:   64,
		MaxKVBestEffortPct:   78.0,
		MaxKVCriticalPct:     96.0,
	}
}

// PriorityLoadShedFilter implements a Gateway API Inference Extension style Filter plugin.
// Lower-priority requests are shed before critical traffic reaches queue saturation, and pods
// missing a requested LoRA adapter are excluded.
type PriorityLoadShedFilter struct {
	cfg FilterConfig
}

// NewPriorityLoadShedFilter constructs a PriorityLoadShedFilter with validated defaults.
func NewPriorityLoadShedFilter(cfg FilterConfig) *PriorityLoadShedFilter {
	if cfg.MaxWaitingBestEffort <= 0 || cfg.MaxWaitingCritical <= 0 {
		return &PriorityLoadShedFilter{cfg: DefaultFilterConfig()}
	}
	return &PriorityLoadShedFilter{cfg: cfg}
}

// Name returns the plugin identifier referenced in EndpointPickerConfig.
func (f *PriorityLoadShedFilter) Name() string {
	return "engineroom-priority-load-shed-filter"
}

// Filter returns only ready pods eligible to serve the request under priority and adapter gates.
func (f *PriorityLoadShedFilter) Filter(
	_ context.Context,
	req InferenceRequest,
	candidates []EndpointMetrics,
) ([]EndpointMetrics, error) {
	isCritical := req.Priority >= PriorityCritical
	maxWait := f.cfg.MaxWaitingBestEffort
	maxKV := f.cfg.MaxKVBestEffortPct
	if isCritical {
		maxWait = f.cfg.MaxWaitingCritical
		maxKV = f.cfg.MaxKVCriticalPct
	}

	eligible := make([]EndpointMetrics, 0, len(candidates))
	for _, pod := range candidates {
		if !pod.Ready {
			continue
		}
		if pod.WaitingQueue > maxWait || pod.KVCacheUsagePct > maxKV {
			continue
		}
		if req.AdapterID != "" && !containsString(pod.LoadedAdapters, req.AdapterID) {
			continue
		}
		eligible = append(eligible, pod)
	}
	if len(eligible) == 0 {
		return nil, ErrNoEligibleEndpoints
	}
	return eligible, nil
}

// ScorerWeights parameterizes composite scoring across prefix affinity, KV slack, and queue depth.
type ScorerWeights struct {
	PrefixAffinity float64
	KVHeadroom     float64
	QueueSlack     float64
}

// DefaultScorerWeights favors prefix-cache locality without starving lightly loaded replicas.
func DefaultScorerWeights() ScorerWeights {
	return ScorerWeights{
		PrefixAffinity: 0.50,
		KVHeadroom:     0.30,
		QueueSlack:     0.20,
	}
}

// ScoredEndpoint binds a candidate pod to its normalized score in [0, 1].
type ScoredEndpoint struct {
	Endpoint EndpointMetrics
	Score    float64
}

// AdapterPrefixScorer scores filtered pods using prefix cache locality, KV capacity slack, and queue depth.
type AdapterPrefixScorer struct {
	weights ScorerWeights
}

// NewAdapterPrefixScorer constructs a normalized [0, 1] composite endpoint scorer.
func NewAdapterPrefixScorer(weights ScorerWeights) *AdapterPrefixScorer {
	sum := weights.PrefixAffinity + weights.KVHeadroom + weights.QueueSlack
	if sum <= 0 {
		weights = DefaultScorerWeights()
	} else {
		weights = ScorerWeights{
			PrefixAffinity: weights.PrefixAffinity / sum,
			KVHeadroom:     weights.KVHeadroom / sum,
			QueueSlack:     weights.QueueSlack / sum,
		}
	}
	return &AdapterPrefixScorer{weights: weights}
}

// Name returns the scorer plugin identifier for EndpointPickerConfig.
func (s *AdapterPrefixScorer) Name() string {
	return "engineroom-adapter-prefix-scorer"
}

// Score computes normalized [0, 1] scores sorted from highest to lowest affinity.
func (s *AdapterPrefixScorer) Score(
	_ context.Context,
	req InferenceRequest,
	candidates []EndpointMetrics,
) []ScoredEndpoint {
	scored := make([]ScoredEndpoint, 0, len(candidates))
	for _, pod := range candidates {
		prefixScore := 0.0
		if req.PrefixHash != "" && pod.WarmPrefixHash == req.PrefixHash {
			prefixScore = 1.0
		}
		kvSlack := clamp01(1.0 - (pod.KVCacheUsagePct / 100.0))
		// Normalize waiting queue exponentially so empty/shallow queues retain clear separation.
		queueSlack := math.Exp(-float64(maxInt(pod.WaitingQueue, 0)) / 8.0)

		total := (s.weights.PrefixAffinity * prefixScore) +
			(s.weights.KVHeadroom * kvSlack) +
			(s.weights.QueueSlack * queueSlack)
		scored = append(scored, ScoredEndpoint{
			Endpoint: pod,
			Score:    math.Round(clamp01(total)*10000.0) / 10000.0,
		})
	}
	sort.SliceStable(scored, func(i, j int) bool {
		if scored[i].Score == scored[j].Score {
			return scored[i].Endpoint.PodName < scored[j].Endpoint.PodName
		}
		return scored[i].Score > scored[j].Score
	})
	return scored
}

// PickEndpoint runs Filter followed by Score and selects the top-ranked target pod.
func PickEndpoint(
	ctx context.Context,
	filter *PriorityLoadShedFilter,
	scorer *AdapterPrefixScorer,
	req InferenceRequest,
	candidates []EndpointMetrics,
) (ScoredEndpoint, error) {
	eligible, err := filter.Filter(ctx, req, candidates)
	if err != nil {
		return ScoredEndpoint{}, err
	}
	ranked := scorer.Score(ctx, req, eligible)
	if len(ranked) == 0 {
		return ScoredEndpoint{}, ErrNoEligibleEndpoints
	}
	return ranked[0], nil
}

func containsString(items []string, target string) bool {
	for _, item := range items {
		if item == target {
			return true
		}
	}
	return false
}

func clamp01(v float64) float64 {
	if v < 0.0 {
		return 0.0
	}
	if v > 1.0 {
		return 1.0
	}
	return v
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
