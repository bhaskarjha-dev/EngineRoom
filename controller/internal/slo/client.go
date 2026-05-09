package slo

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
)

// MetricsSnapshot summarizes Sloth multi-window error budget burn rates and request counts.
type MetricsSnapshot struct {
	FastBurnRate  float64
	SlowBurnRate  float64
	P95TTFTMs     float64
	RequestsTotal int64
}

// Client queries Prometheus/Sloth SLO metrics for a given InferencePool/adapter rollout.
type Client interface {
	QuerySnapshot(ctx context.Context, poolName, adapterName string) (MetricsSnapshot, error)
}

// PrometheusClient executes instant PromQL queries against Prometheus HTTP API v1.
type PrometheusClient struct {
	BaseURL string
	HTTP    *http.Client
}

// NewPrometheusClient constructs a Prometheus SLO client.
func NewPrometheusClient(baseURL string) *PrometheusClient {
	return &PrometheusClient{
		BaseURL: strings.TrimRight(baseURL, "/"),
		HTTP:    &http.Client{Timeout: 5 * time.Second},
	}
}

func (c *PrometheusClient) queryScalar(ctx context.Context, promql string) (float64, error) {
	endpoint := fmt.Sprintf("%s/api/v1/query?query=%s", c.BaseURL, url.QueryEscape(promql))
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return 0, err
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return 0, fmt.Errorf("prometheus query failed: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("prometheus returned status %d", resp.StatusCode)
	}

	var decoded struct {
		Status string `json:"status"`
		Data   struct {
			Result []struct {
				Value [2]any `json:"value"`
			} `json:"result"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
		return 0, fmt.Errorf("decode prometheus response: %w", err)
	}
	if decoded.Status != "success" {
		return 0, fmt.Errorf("prometheus query status=%q", decoded.Status)
	}
	if len(decoded.Data.Result) == 0 {
		return 0, nil
	}
	strVal, ok := decoded.Data.Result[0].Value[1].(string)
	if !ok {
		return 0, fmt.Errorf("unexpected scalar type from prometheus")
	}
	return strconv.ParseFloat(strVal, 64)
}

// QuerySnapshot fetches fast burn, slow burn, p95 TTFT, and request volume for the candidate adapter.
func (c *PrometheusClient) QuerySnapshot(ctx context.Context, poolName, adapterName string) (MetricsSnapshot, error) {
	fast, err := c.queryScalar(ctx, fmt.Sprintf(`max(engineroom:slo_burn_rate_5m{pool=%q,adapter=%q})`, poolName, adapterName))
	if err != nil {
		return MetricsSnapshot{}, err
	}
	slow, err := c.queryScalar(ctx, fmt.Sprintf(`max(engineroom:slo_burn_rate_30m{pool=%q,adapter=%q})`, poolName, adapterName))
	if err != nil {
		return MetricsSnapshot{}, err
	}
	ttft, err := c.queryScalar(ctx, fmt.Sprintf(`max(engineroom:ttft_p95_ms{pool=%q,adapter=%q})`, poolName, adapterName))
	if err != nil {
		return MetricsSnapshot{}, err
	}
	reqs, err := c.queryScalar(ctx, fmt.Sprintf(`sum(engineroom:adapter_requests_total{pool=%q,adapter=%q})`, poolName, adapterName))
	if err != nil {
		return MetricsSnapshot{}, err
	}
	return MetricsSnapshot{
		FastBurnRate:  fast,
		SlowBurnRate:  slow,
		P95TTFTMs:     ttft,
		RequestsTotal: int64(reqs),
	}, nil
}
