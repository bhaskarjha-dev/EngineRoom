package registry

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// ArtifactMeta describes a registered adapter version from MLflow.
type ArtifactMeta struct {
	Name        string `json:"name"`
	Version     string `json:"version"`
	SHA256      string `json:"sha256"`
	ArtifactURI string `json:"artifact_uri"`
}

// Client verifies immutable adapter digests before rollout promotion.
type Client interface {
	ResolveAdapter(ctx context.Context, registryURI, name, version, expectedSHA string) (ArtifactMeta, error)
}

// HTTPClient queries an MLflow 3.18 tracking/registry HTTP endpoint or local JSON summary server.
type HTTPClient struct {
	HTTP *http.Client
}

// NewHTTPClient creates an HTTP registry client with bounded timeouts.
func NewHTTPClient() *HTTPClient {
	return &HTTPClient{
		HTTP: &http.Client{Timeout: 5 * time.Second},
	}
}

// ResolveAdapter verifies the adapter exists in the registry and matches expectedSHA.
func (c *HTTPClient) ResolveAdapter(ctx context.Context, registryURI, name, version, expectedSHA string) (ArtifactMeta, error) {
	if strings.TrimSpace(expectedSHA) == "" {
		return ArtifactMeta{}, fmt.Errorf("adapter %q requires non-empty sha256", name)
	}
	if strings.HasPrefix(registryURI, "mock://") {
		return ArtifactMeta{
			Name:        name,
			Version:     version,
			SHA256:      expectedSHA,
			ArtifactURI: fmt.Sprintf("mlflow://adapters/%s/%s", name, version),
		}, nil
	}

	url := fmt.Sprintf("%s/api/2.0/mlflow/model-versions/get?name=%s&version=%s", strings.TrimRight(registryURI, "/"), name, version)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return ArtifactMeta{}, err
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return ArtifactMeta{}, fmt.Errorf("registry request failed: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return ArtifactMeta{}, fmt.Errorf("registry returned status %d", resp.StatusCode)
	}

	var payload struct {
		ModelVersion struct {
			Name    string `json:"name"`
			Version string `json:"version"`
			Source  string `json:"source"`
			Tags    []struct {
				Key   string `json:"key"`
				Value string `json:"value"`
			} `json:"tags"`
		} `json:"model_version"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return ArtifactMeta{}, fmt.Errorf("decode registry response: %w", err)
	}

	actualSHA := ""
	for _, t := range payload.ModelVersion.Tags {
		if t.Key == "engineroom.adapter.sha256" || t.Key == "sha256" {
			actualSHA = t.Value
			break
		}
	}
	if actualSHA == "" || !strings.EqualFold(actualSHA, expectedSHA) {
		return ArtifactMeta{}, fmt.Errorf("adapter sha256 mismatch: registry=%q expected=%q", actualSHA, expectedSHA)
	}
	return ArtifactMeta{
		Name:        name,
		Version:     version,
		SHA256:      actualSHA,
		ArtifactURI: payload.ModelVersion.Source,
	}, nil
}
