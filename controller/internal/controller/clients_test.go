package controller

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/bhaskarjha-dev/engineroom/controller/internal/holdout"
	"github.com/bhaskarjha-dev/engineroom/controller/internal/registry"
	"github.com/bhaskarjha-dev/engineroom/controller/internal/slo"
)

func TestHTTPClientsAndDecisionOnlyBoundary(t *testing.T) {
	ctx := context.Background()

	regSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model_version": map[string]any{
				"name":    "regulatory-extract-v1",
				"version": "2",
				"source":  "mlflow-artifacts:/1/model",
				"tags": []map[string]string{
					{"key": "engineroom.adapter.sha256", "value": "abc123"},
				},
			},
		})
	}))
	defer regSrv.Close()

	reg := registry.NewHTTPClient()
	meta, err := reg.ResolveAdapter(ctx, regSrv.URL, "regulatory-extract-v1", "2", "abc123")
	if err != nil || meta.SHA256 != "abc123" {
		t.Fatalf("unexpected registry error: meta=%+v err=%v", meta, err)
	}
	if _, err := reg.ResolveAdapter(ctx, regSrv.URL, "regulatory-extract-v1", "2", "wrong"); err == nil {
		t.Fatalf("expected sha256 mismatch error")
	}

	hoSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(holdout.Verdict{
			Passed:     true,
			ScoreDelta: 0.2,
			CILow:      -0.8,
			Reason:     "within parity gate",
		})
	}))
	defer hoSrv.Close()

	ho := holdout.NewHTTPClient(hoSrv.URL)
	v, err := ho.CheckGate(ctx, "extraction", "regulatory-extract-v1", "abc123", -2.0, -2.0)
	if err != nil || !v.Passed {
		t.Fatalf("unexpected holdout check failure: v=%+v err=%v", v, err)
	}

	promSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query().Get("query")
		val := "0.15"
		if strings.Contains(q, "ttft") {
			val = "480.5"
		} else if strings.Contains(q, "requests_total") {
			val = "320"
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status": "success",
			"data": map[string]any{
				"result": []map[string]any{
					{"value": []any{1700000000, val}},
				},
			},
		})
	}))
	defer promSrv.Close()

	prom := slo.NewPrometheusClient(promSrv.URL)
	snap, err := prom.QuerySnapshot(ctx, "engineroom-pool", "regulatory-extract-v1")
	if err != nil || snap.RequestsTotal != 320 || snap.P95TTFTMs != 480.5 {
		t.Fatalf("unexpected prometheus snapshot: %+v err=%v", snap, err)
	}

	// Enforce decision-only boundary: controller source contains zero reverse proxy routing logic
	err = filepath.Walk(filepath.Join("..", ".."), func(path string, info os.FileInfo, walkErr error) error {
		if walkErr != nil || info.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return walkErr
		}
		raw, readErr := os.ReadFile(path)
		if readErr != nil {
			return readErr
		}
		if strings.Contains(string(raw), "httputil.NewSingleHostReverseProxy") || strings.Contains(string(raw), "ServeHTTP(") {
			t.Fatalf("decision-only controller violation: proxy routing detected in %s", path)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("boundary walk failed: %v", err)
	}
}
