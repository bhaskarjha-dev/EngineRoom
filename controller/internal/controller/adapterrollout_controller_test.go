package controller

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/envtest"

	engineroomv1alpha1 "github.com/bhaskarjha-dev/engineroom/controller/api/v1alpha1"
	"github.com/bhaskarjha-dev/engineroom/controller/internal/holdout"
	"github.com/bhaskarjha-dev/engineroom/controller/internal/registry"
	"github.com/bhaskarjha-dev/engineroom/controller/internal/slo"
)

type fakeRegistry struct{}

func (f *fakeRegistry) ResolveAdapter(_ context.Context, _, name, version, expectedSHA string) (registry.ArtifactMeta, error) {
	if expectedSHA == "" || expectedSHA == "mismatch" {
		return registry.ArtifactMeta{}, errors.New("digest mismatch")
	}
	return registry.ArtifactMeta{Name: name, Version: version, SHA256: expectedSHA}, nil
}

type fakeHoldout struct {
	mu      sync.Mutex
	verdict holdout.Verdict
	err     error
}

func (f *fakeHoldout) CheckGate(_ context.Context, _, _, _ string, _, _ float64) (holdout.Verdict, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.verdict, f.err
}

type fakeSLO struct {
	mu   sync.Mutex
	snap slo.MetricsSnapshot
	err  error
}

func (f *fakeSLO) QuerySnapshot(_ context.Context, _, _ string) (slo.MetricsSnapshot, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.snap, f.err
}

func setupEnvTest(t *testing.T) (client.Client, *runtime.Scheme, func()) {
	t.Helper()
	if os.Getenv("KUBEBUILDER_ASSETS") == "" {
		t.Skip("KUBEBUILDER_ASSETS not set; skipping envtest integration suite")
	}

	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatalf("add k8s scheme: %v", err)
	}
	if err := engineroomv1alpha1.AddToScheme(scheme); err != nil {
		t.Fatalf("add engineroom scheme: %v", err)
	}

	crdDir := filepath.Join("..", "..", "..", "deploy", "chart", "crds")
	testEnv := &envtest.Environment{
		CRDDirectoryPaths:     []string{crdDir},
		ErrorIfCRDPathMissing: true,
	}
	cfg, err := testEnv.Start()
	if err != nil {
		t.Fatalf("start envtest: %v", err)
	}

	k8sClient, err := client.New(cfg, client.Options{Scheme: scheme})
	if err != nil {
		_ = testEnv.Stop()
		t.Fatalf("create k8s client: %v", err)
	}

	return k8sClient, scheme, func() {
		if stopErr := testEnv.Stop(); stopErr != nil {
			t.Logf("warning stopping envtest: %v", stopErr)
		}
	}
}

func newRollout(name string) *engineroomv1alpha1.AdapterRollout {
	return &engineroomv1alpha1.AdapterRollout{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: "default",
		},
		Spec: engineroomv1alpha1.AdapterRolloutSpec{
			BaseModel:   "Qwen/Qwen3-4B",
			PoolRef:     engineroomv1alpha1.PoolRef{Name: "engineroom-pool", Namespace: "default"},
			RegistryURI: "mock://mlflow",
			BaselineAdapter: engineroomv1alpha1.AdapterRef{
				Name:    "baseline-extract",
				Version: "1",
				SHA256:  "1111111111111111",
			},
			TargetAdapter: engineroomv1alpha1.AdapterRef{
				Name:    "regulatory-extract-v1",
				Version: "2",
				SHA256:  "2222222222222222",
			},
			CanarySteps:     []int32{10, 50, 100},
			MinRequests:     100,
			MinStepDuration: metav1.Duration{Duration: 30 * time.Second},
			HoldoutGate: engineroomv1alpha1.HoldoutGateSpec{
				SuiteName:     "extraction",
				MinScoreDelta: -2.0,
				MinCILow:      -2.0,
			},
			SLOGate: engineroomv1alpha1.SLOGateSpec{
				MaxFastBurnRate: 2.0,
				MaxSlowBurnRate: 1.5,
				MaxP95TTFTMs:    1000.0,
			},
		},
	}
}

func reconcileUntilDone(
	t *testing.T,
	ctx context.Context,
	r *AdapterRolloutReconciler,
	key types.NamespacedName,
	steps int,
) engineroomv1alpha1.AdapterRollout {
	t.Helper()
	for i := 0; i < steps; i++ {
		if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
			t.Fatalf("reconcile step %d failed: %v", i, err)
		}
	}
	var out engineroomv1alpha1.AdapterRollout
	if err := r.Get(ctx, key, &out); err != nil {
		t.Fatalf("get rollout failed: %v", err)
	}
	return out
}

func TestAdapterRolloutEnvTestScenarios(t *testing.T) {
	k8sClient, scheme, cleanup := setupEnvTest(t)
	defer cleanup()
	ctx := context.Background()

	t.Run("1_happy_path_canary_promotion_updates_decision_configmap", func(t *testing.T) {
		clk := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		ho := &fakeHoldout{verdict: holdout.Verdict{Passed: true, ScoreDelta: 0.4, CILow: -0.3, Reason: "ok"}}
		sl := &fakeSLO{snap: slo.MetricsSnapshot{FastBurnRate: 0.2, SlowBurnRate: 0.1, P95TTFTMs: 420, RequestsTotal: 250}}
		rec := &AdapterRolloutReconciler{
			Client:   k8sClient,
			Scheme:   scheme,
			Registry: &fakeRegistry{},
			Holdout:  ho,
			SLO:      sl,
			Now:      func() time.Time { return clk },
		}

		ro := newRollout("ro-promote")
		if err := k8sClient.Create(ctx, ro); err != nil {
			t.Fatalf("create rollout: %v", err)
		}
		key := types.NamespacedName{Name: ro.Name, Namespace: ro.Namespace}

		// Finalizer -> Validating -> Canary(10%)
		got := reconcileUntilDone(t, ctx, rec, key, 3)
		if got.Status.Phase != engineroomv1alpha1.PhaseCanary || got.Status.CurrentWeight != 10 {
			t.Fatalf("expected Canary 10%%, got phase=%s weight=%d", got.Status.Phase, got.Status.CurrentWeight)
		}

		// Advance clock past minStepDuration -> Canary(50%)
		clk = clk.Add(45 * time.Second)
		got = reconcileUntilDone(t, ctx, rec, key, 1)
		if got.Status.CurrentWeight != 50 {
			t.Fatalf("expected Canary 50%%, got weight=%d", got.Status.CurrentWeight)
		}

		// Advance clock again -> Promoted(100%)
		clk = clk.Add(45 * time.Second)
		got = reconcileUntilDone(t, ctx, rec, key, 1)
		if got.Status.Phase != engineroomv1alpha1.PhasePromoted || got.Status.CurrentWeight != 100 {
			t.Fatalf("expected Promoted 100%%, got phase=%s weight=%d", got.Status.Phase, got.Status.CurrentWeight)
		}

		var cm corev1.ConfigMap
		if err := k8sClient.Get(ctx, types.NamespacedName{Name: decisionConfigMapName(&got), Namespace: "default"}, &cm); err != nil {
			t.Fatalf("expected decision ConfigMap: %v", err)
		}
		var payload map[string]any
		if err := json.Unmarshal([]byte(cm.Data["routing-decision.json"]), &payload); err != nil {
			t.Fatalf("unmarshal decision json: %v", err)
		}
		if payload["targetWeight"] != float64(100) || payload["phase"] != "Promoted" {
			t.Fatalf("unexpected gateway decision payload: %v", payload)
		}
	})

	t.Run("2_holdout_gate_failure_triggers_immediate_rollback", func(t *testing.T) {
		ro := newRollout("ro-holdout-fail")
		if err := k8sClient.Create(ctx, ro); err != nil {
			t.Fatalf("create: %v", err)
		}
		rec := &AdapterRolloutReconciler{
			Client:   k8sClient,
			Scheme:   scheme,
			Registry: &fakeRegistry{},
			Holdout:  &fakeHoldout{verdict: holdout.Verdict{Passed: false, ScoreDelta: -3.2, CILow: -4.1, Reason: "regression"}},
			SLO:      &fakeSLO{},
		}
		key := types.NamespacedName{Name: ro.Name, Namespace: ro.Namespace}
		got := reconcileUntilDone(t, ctx, rec, key, 3)
		if got.Status.Phase != engineroomv1alpha1.PhaseRolledBack || got.Status.CurrentWeight != 0 {
			t.Fatalf("expected RolledBack 0%%, got phase=%s weight=%d", got.Status.Phase, got.Status.CurrentWeight)
		}
	})

	t.Run("3_burn_rate_breach_triggers_rollback", func(t *testing.T) {
		clk := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		rec := &AdapterRolloutReconciler{
			Client:   k8sClient,
			Scheme:   scheme,
			Registry: &fakeRegistry{},
			Holdout:  &fakeHoldout{verdict: holdout.Verdict{Passed: true, ScoreDelta: 0.1, CILow: -0.5}},
			SLO:      &fakeSLO{snap: slo.MetricsSnapshot{FastBurnRate: 3.4, SlowBurnRate: 1.8, P95TTFTMs: 1350, RequestsTotal: 300}},
			Now:      func() time.Time { return clk },
		}
		ro := newRollout("ro-burn-breach")
		if err := k8sClient.Create(ctx, ro); err != nil {
			t.Fatalf("create: %v", err)
		}
		key := types.NamespacedName{Name: ro.Name, Namespace: ro.Namespace}
		got := reconcileUntilDone(t, ctx, rec, key, 4)
		if got.Status.Phase != engineroomv1alpha1.PhaseRolledBack || got.Status.CurrentWeight != 0 {
			t.Fatalf("expected RolledBack on burn breach, got phase=%s weight=%d", got.Status.Phase, got.Status.CurrentWeight)
		}
	})

	t.Run("4_insufficient_traffic_holds_canary_step", func(t *testing.T) {
		clk := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		rec := &AdapterRolloutReconciler{
			Client:   k8sClient,
			Scheme:   scheme,
			Registry: &fakeRegistry{},
			Holdout:  &fakeHoldout{verdict: holdout.Verdict{Passed: true}},
			SLO:      &fakeSLO{snap: slo.MetricsSnapshot{FastBurnRate: 0.1, SlowBurnRate: 0.1, P95TTFTMs: 300, RequestsTotal: 15}},
			Now:      func() time.Time { return clk },
		}
		ro := newRollout("ro-low-traffic")
		if err := k8sClient.Create(ctx, ro); err != nil {
			t.Fatalf("create: %v", err)
		}
		key := types.NamespacedName{Name: ro.Name, Namespace: ro.Namespace}
		_ = reconcileUntilDone(t, ctx, rec, key, 3)
		clk = clk.Add(2 * time.Minute)
		got := reconcileUntilDone(t, ctx, rec, key, 2)
		if got.Status.Phase != engineroomv1alpha1.PhaseCanary || got.Status.CurrentWeight != 10 {
			t.Fatalf("expected hold at Canary 10%% when requests < minRequests, got %s %d%%", got.Status.Phase, got.Status.CurrentWeight)
		}
	})

	t.Run("5_prometheus_outage_holds_without_blind_promotion", func(t *testing.T) {
		clk := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		rec := &AdapterRolloutReconciler{
			Client:   k8sClient,
			Scheme:   scheme,
			Registry: &fakeRegistry{},
			Holdout:  &fakeHoldout{verdict: holdout.Verdict{Passed: true}},
			SLO:      &fakeSLO{err: errors.New("connection refused")},
			Now:      func() time.Time { return clk },
		}
		ro := newRollout("ro-prom-outage")
		if err := k8sClient.Create(ctx, ro); err != nil {
			t.Fatalf("create: %v", err)
		}
		key := types.NamespacedName{Name: ro.Name, Namespace: ro.Namespace}
		got := reconcileUntilDone(t, ctx, rec, key, 5)
		if got.Status.Phase != engineroomv1alpha1.PhaseCanary || got.Status.CurrentWeight != 10 {
			t.Fatalf("expected safe Canary hold during telemetry outage, got %s %d%%", got.Status.Phase, got.Status.CurrentWeight)
		}
	})

	t.Run("6_controller_restart_resumes_idempotently_and_7_finalizer_cleans_up", func(t *testing.T) {
		clk := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		ho := &fakeHoldout{verdict: holdout.Verdict{Passed: true}}
		sl := &fakeSLO{snap: slo.MetricsSnapshot{FastBurnRate: 0.2, SlowBurnRate: 0.1, P95TTFTMs: 390, RequestsTotal: 250}}

		rec1 := &AdapterRolloutReconciler{
			Client:   k8sClient,
			Scheme:   scheme,
			Registry: &fakeRegistry{},
			Holdout:  ho,
			SLO:      sl,
			Now:      func() time.Time { return clk },
		}
		ro := newRollout("ro-restart-finalizer")
		if err := k8sClient.Create(ctx, ro); err != nil {
			t.Fatalf("create: %v", err)
		}
		key := types.NamespacedName{Name: ro.Name, Namespace: ro.Namespace}
		got := reconcileUntilDone(t, ctx, rec1, key, 3)
		if got.Status.CurrentWeight != 10 {
			t.Fatalf("expected 10%% before simulated restart, got %d%%", got.Status.CurrentWeight)
		}

		// Fresh reconciler instance simulating pod restart
		clk = clk.Add(45 * time.Second)
		rec2 := &AdapterRolloutReconciler{
			Client:   k8sClient,
			Scheme:   scheme,
			Registry: &fakeRegistry{},
			Holdout:  ho,
			SLO:      sl,
			Now:      func() time.Time { return clk },
		}
		got = reconcileUntilDone(t, ctx, rec2, key, 1)
		if got.Status.CurrentWeight != 50 {
			t.Fatalf("expected resumed Canary 50%%, got %d%%", got.Status.CurrentWeight)
		}

		// Delete rollout and verify finalizer cleans up ConfigMap + object
		if err := k8sClient.Delete(ctx, &got); err != nil {
			t.Fatalf("delete rollout: %v", err)
		}
		_, err := rec2.Reconcile(ctx, ctrl.Request{NamespacedName: key})
		if err != nil {
			t.Fatalf("finalizer reconcile failed: %v", err)
		}
		var cm corev1.ConfigMap
		if err := k8sClient.Get(ctx, types.NamespacedName{Name: decisionConfigMapName(&got), Namespace: "default"}, &cm); err == nil {
			t.Fatalf("expected decision ConfigMap to be cleaned up on deletion")
		}
	})
}
