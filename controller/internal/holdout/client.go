package holdout

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// Verdict captures the Holdout C2 evaluation gate outcome for an adapter candidate.
type Verdict struct {
	Passed     bool    `json:"passed"`
	ScoreDelta float64 `json:"score_delta"`
	CILow      float64 `json:"ci_low"`
	Reason     string  `json:"reason"`
}

// GateClient checks whether the candidate adapter meets Holdout parity gates.
type GateClient interface {
	CheckGate(ctx context.Context, suiteName, adapterName, sha256 string, minDelta, minCILow float64) (Verdict, error)
}

// HTTPClient fetches Holdout C2 gate results over HTTP.
type HTTPClient struct {
	BaseURL string
	HTTP    *http.Client
}

// NewHTTPClient creates an HTTP Holdout gate client.
func NewHTTPClient(baseURL string) *HTTPClient {
	return &HTTPClient{
		BaseURL: strings.TrimRight(baseURL, "/"),
		HTTP:    &http.Client{Timeout: 5 * time.Second},
	}
}

// CheckGate queries Holdout's C2 gate endpoint for the target adapter SHA.
func (c *HTTPClient) CheckGate(ctx context.Context, suiteName, adapterName, sha256 string, minDelta, minCILow float64) (Verdict, error) {
	url := fmt.Sprintf("%s/v1/gates/%s?adapter=%s&sha256=%s", c.BaseURL, suiteName, adapterName, sha256)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return Verdict{}, err
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return Verdict{}, fmt.Errorf("holdout gate request failed: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return Verdict{}, fmt.Errorf("holdout gate returned status %d", resp.StatusCode)
	}

	var v Verdict
	if err := json.NewDecoder(resp.Body).Decode(&v); err != nil {
		return Verdict{}, fmt.Errorf("decode holdout gate verdict: %w", err)
	}
	if v.ScoreDelta < minDelta || v.CILow <= minCILow {
		v.Passed = false
	}
	return v, nil
}
