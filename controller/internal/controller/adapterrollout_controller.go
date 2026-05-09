package controller

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/log"

	engineroomv1alpha1 "github.com/bhaskarjha-dev/engineroom/controller/api/v1alpha1"
	"github.com/bhaskarjha-dev/engineroom/controller/internal/holdout"
	"github.com/bhaskarjha-dev/engineroom/controller/internal/registry"
	"github.com/bhaskarjha-dev/engineroom/controller/internal/slo"
)

const (
	// FinalizerName ensures rollout routing decision state is cleaned up when deleted.
	FinalizerName = "engineroom.bhaskarjha.dev/rollout-cleanup"
	requeueDelay  = 15 * time.Second
)

// AdapterRolloutReconciler reconciles AdapterRollout objects purely as a control-plane decider.
// It publishes target adapter weights into a gateway ConfigMap and updates status without routing traffic itself.
type AdapterRolloutReconciler struct {
	client.Client
	Scheme   *runtime.Scheme
	Registry registry.Client
	Holdout  holdout.GateClient
	SLO      slo.Client
	Now      func() time.Time
}

func (r *AdapterRolloutReconciler) now() time.Time {
	if r.Now != nil {
		return r.Now()
	}
	return time.Now().UTC()
}

// Reconcile drives the AdapterRollout state machine: Pending -> Validating -> Canary -> Promoted | RolledBack.
func (r *AdapterRolloutReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	logger := log.FromContext(ctx)

	var rollout engineroomv1alpha1.AdapterRollout
	if err := r.Get(ctx, req.NamespacedName, &rollout); err != nil {
		if apierrors.IsNotFound(err) {
			return ctrl.Result{}, nil
		}
		return ctrl.Result{}, err
	}

	// Finalizer lifecycle handling
	if !rollout.DeletionTimestamp.IsZero() {
		if controllerutil.ContainsFinalizer(&rollout, FinalizerName) {
			if err := r.cleanupDecisionState(ctx, &rollout); err != nil {
				return ctrl.Result{}, err
			}
			controllerutil.RemoveFinalizer(&rollout, FinalizerName)
			if err := r.Update(ctx, &rollout); err != nil {
				return ctrl.Result{}, err
			}
		}
		return ctrl.Result{}, nil
	}

	if !controllerutil.ContainsFinalizer(&rollout, FinalizerName) {
		controllerutil.AddFinalizer(&rollout, FinalizerName)
		if err := r.Update(ctx, &rollout); err != nil {
			return ctrl.Result{}, err
		}
		return ctrl.Result{RequeueAfter: time.Millisecond}, nil
	}

	// Terminal phases remain idempotent unless target adapter changes
	if rollout.Status.Phase == engineroomv1alpha1.PhasePromoted || rollout.Status.Phase == engineroomv1alpha1.PhaseRolledBack {
		if rollout.Status.ActiveAdapterDigest == rollout.Spec.TargetAdapter.SHA256 || rollout.Status.Phase == engineroomv1alpha1.PhaseRolledBack {
			return ctrl.Result{}, nil
		}
	}

	if rollout.Status.Phase == "" || rollout.Status.Phase == engineroomv1alpha1.PhasePending {
		rollout.Status.Phase = engineroomv1alpha1.PhaseValidating
		rollout.Status.BaselineWeight = 100
		rollout.Status.CurrentWeight = 0
		rollout.Status.StepIndex = 0
		rollout.Status.Reason = "Initialized validation against registry and Holdout gate"
		if err := r.syncGatewayDecisionConfigMap(ctx, &rollout); err != nil {
			return ctrl.Result{}, err
		}
		if err := r.Status().Update(ctx, &rollout); err != nil {
			return ctrl.Result{}, err
		}
		return ctrl.Result{RequeueAfter: time.Millisecond}, nil
	}

	// Verify immutable registry digest before admitting or advancing canary
	metaArtifact, err := r.Registry.ResolveAdapter(
		ctx,
		rollout.Spec.RegistryURI,
		rollout.Spec.TargetAdapter.Name,
		rollout.Spec.TargetAdapter.Version,
		rollout.Spec.TargetAdapter.SHA256,
	)
	if err != nil {
		rollout.Status.Phase = engineroomv1alpha1.PhaseFailed
		rollout.Status.CurrentWeight = 0
		rollout.Status.BaselineWeight = 100
		rollout.Status.Reason = fmt.Sprintf("Registry verification failed: %v", err)
		setCondition(&rollout.Status.Conditions, "Ready", metav1.ConditionFalse, "RegistryError", rollout.Status.Reason)
		_ = r.syncGatewayDecisionConfigMap(ctx, &rollout)
		if updErr := r.Status().Update(ctx, &rollout); updErr != nil {
			return ctrl.Result{}, updErr
		}
		return ctrl.Result{}, nil
	}

	// Evaluate Holdout C2 gate
	verdict, err := r.Holdout.CheckGate(
		ctx,
		rollout.Spec.HoldoutGate.SuiteName,
		rollout.Spec.TargetAdapter.Name,
		metaArtifact.SHA256,
		rollout.Spec.HoldoutGate.MinScoreDelta,
		rollout.Spec.HoldoutGate.MinCILow,
	)
	if err != nil {
		rollout.Status.Reason = fmt.Sprintf("Holdout gate unavailable (holding): %v", err)
		setCondition(&rollout.Status.Conditions, "HoldoutGatePassing", metav1.ConditionUnknown, "HoldoutUnavailable", rollout.Status.Reason)
		if updErr := r.Status().Update(ctx, &rollout); updErr != nil {
			return ctrl.Result{}, updErr
		}
		return ctrl.Result{RequeueAfter: requeueDelay}, nil
	}

	rollout.Status.HoldoutPassed = verdict.Passed
	if !verdict.Passed {
		return r.triggerRollback(ctx, &rollout, fmt.Sprintf("Holdout gate failed: delta=%.2f ci_low=%.2f (%s)", verdict.ScoreDelta, verdict.CILow, verdict.Reason))
	}
	setCondition(&rollout.Status.Conditions, "HoldoutGatePassing", metav1.ConditionTrue, "HoldoutPassed", "Holdout C2 evaluation gate satisfied")

	// Start Canary stage at step 0 if coming from Validating
	steps := rollout.Spec.CanarySteps
	if len(steps) == 0 {
		steps = []int32{10, 50, 100}
	}

	if rollout.Status.Phase == engineroomv1alpha1.PhaseValidating {
		nowTime := metav1.NewTime(r.now())
		rollout.Status.Phase = engineroomv1alpha1.PhaseCanary
		rollout.Status.StepIndex = 0
		rollout.Status.CurrentWeight = steps[0]
		rollout.Status.BaselineWeight = 100 - steps[0]
		rollout.Status.StepStartedAt = &nowTime
		rollout.Status.Reason = fmt.Sprintf("Entered canary step 0 at %d%% weight", steps[0])
		if err := r.syncGatewayDecisionConfigMap(ctx, &rollout); err != nil {
			return ctrl.Result{}, err
		}
		if err := r.Status().Update(ctx, &rollout); err != nil {
			return ctrl.Result{}, err
		}
		return ctrl.Result{RequeueAfter: requeueDelay}, nil
	}

	// Query Sloth multi-window error-budget burn rate and request count
	snap, err := r.SLO.QuerySnapshot(ctx, rollout.Spec.PoolRef.Name, rollout.Spec.TargetAdapter.Name)
	if err != nil {
		// Telemetry outage: hold current canary weights safely without blind promotion
		rollout.Status.Reason = fmt.Sprintf("Telemetry outage (holding canary step): %v", err)
		setCondition(&rollout.Status.Conditions, "ErrorBudgetHealthy", metav1.ConditionUnknown, "PrometheusUnavailable", rollout.Status.Reason)
		if updErr := r.Status().Update(ctx, &rollout); updErr != nil {
			return ctrl.Result{}, updErr
		}
		return ctrl.Result{RequeueAfter: requeueDelay}, nil
	}

	rollout.Status.FastBurnRate = snap.FastBurnRate
	rollout.Status.SlowBurnRate = snap.SlowBurnRate
	rollout.Status.ObservedP95TTFTMs = snap.P95TTFTMs
	rollout.Status.ObservedRequests = snap.RequestsTotal

	if snap.FastBurnRate > rollout.Spec.SLOGate.MaxFastBurnRate ||
		snap.SlowBurnRate > rollout.Spec.SLOGate.MaxSlowBurnRate ||
		(rollout.Spec.SLOGate.MaxP95TTFTMs > 0 && snap.P95TTFTMs > rollout.Spec.SLOGate.MaxP95TTFTMs) {
		return r.triggerRollback(
			ctx,
			&rollout,
			fmt.Sprintf("SLO burn-rate breach: fast=%.2f slow=%.2f p95_ttft_ms=%.1f", snap.FastBurnRate, snap.SlowBurnRate, snap.P95TTFTMs),
		)
	}
	setCondition(&rollout.Status.Conditions, "ErrorBudgetHealthy", metav1.ConditionTrue, "WithinBudget", "Sloth multi-window burn rate within budget")

	// Check minRequests and minStepDuration before stepping forward
	stepAge := time.Duration(0)
	if rollout.Status.StepStartedAt != nil {
		stepAge = r.now().Sub(rollout.Status.StepStartedAt.Time)
	}
	if snap.RequestsTotal < rollout.Spec.MinRequests || stepAge < rollout.Spec.MinStepDuration.Duration {
		rollout.Status.Reason = fmt.Sprintf(
			"Holding canary step %d (%d/%d requests, %s/%s elapsed)",
			rollout.Status.StepIndex,
			snap.RequestsTotal,
			rollout.Spec.MinRequests,
			stepAge.Round(time.Second),
			rollout.Spec.MinStepDuration.Duration,
		)
		if err := r.Status().Update(ctx, &rollout); err != nil {
			return ctrl.Result{}, err
		}
		return ctrl.Result{RequeueAfter: requeueDelay}, nil
	}

	nextIdx := rollout.Status.StepIndex + 1
	if nextIdx < len(steps) && steps[nextIdx] < 100 {
		nowTime := metav1.NewTime(r.now())
		rollout.Status.StepIndex = nextIdx
		rollout.Status.CurrentWeight = steps[nextIdx]
		rollout.Status.BaselineWeight = 100 - steps[nextIdx]
		rollout.Status.StepStartedAt = &nowTime
		rollout.Status.Reason = fmt.Sprintf("Advanced canary to step %d (%d%% weight)", nextIdx, steps[nextIdx])
		logger.Info("advancing canary step", "rollout", rollout.Name, "step", nextIdx, "weight", steps[nextIdx])
		if err := r.syncGatewayDecisionConfigMap(ctx, &rollout); err != nil {
			return ctrl.Result{}, err
		}
		if err := r.Status().Update(ctx, &rollout); err != nil {
			return ctrl.Result{}, err
		}
		return ctrl.Result{RequeueAfter: requeueDelay}, nil
	}

	// Promote cleanly to 100%
	rollout.Status.Phase = engineroomv1alpha1.PhasePromoted
	rollout.Status.StepIndex = len(steps) - 1
	rollout.Status.CurrentWeight = 100
	rollout.Status.BaselineWeight = 0
	rollout.Status.ActiveAdapterDigest = metaArtifact.SHA256
	rollout.Status.Reason = fmt.Sprintf("Promoted adapter %s@%s (%s)", metaArtifact.Name, metaArtifact.Version, metaArtifact.SHA256)
	setCondition(&rollout.Status.Conditions, "Ready", metav1.ConditionTrue, "Promoted", rollout.Status.Reason)
	if err := r.syncGatewayDecisionConfigMap(ctx, &rollout); err != nil {
		return ctrl.Result{}, err
	}
	if err := r.Status().Update(ctx, &rollout); err != nil {
		return ctrl.Result{}, err
	}
	return ctrl.Result{}, nil
}

func (r *AdapterRolloutReconciler) triggerRollback(ctx context.Context, rollout *engineroomv1alpha1.AdapterRollout, reason string) (ctrl.Result, error) {
	rollout.Status.Phase = engineroomv1alpha1.PhaseRolledBack
	rollout.Status.CurrentWeight = 0
	rollout.Status.BaselineWeight = 100
	rollout.Status.Reason = reason
	setCondition(&rollout.Status.Conditions, "Ready", metav1.ConditionFalse, "RolledBack", reason)
	setCondition(&rollout.Status.Conditions, "ErrorBudgetHealthy", metav1.ConditionFalse, "BurnRateOrGateBreach", reason)
	if err := r.syncGatewayDecisionConfigMap(ctx, rollout); err != nil {
		return ctrl.Result{}, err
	}
	if err := r.Status().Update(ctx, rollout); err != nil {
		return ctrl.Result{}, err
	}
	return ctrl.Result{}, nil
}

func decisionConfigMapName(rollout *engineroomv1alpha1.AdapterRollout) string {
	return fmt.Sprintf("adapter-decision-%s", rollout.Name)
}

func (r *AdapterRolloutReconciler) syncGatewayDecisionConfigMap(ctx context.Context, rollout *engineroomv1alpha1.AdapterRollout) error {
	payload := map[string]any{
		"pool":            rollout.Spec.PoolRef.Name,
		"baseModel":       rollout.Spec.BaseModel,
		"phase":           rollout.Status.Phase,
		"baselineAdapter": rollout.Spec.BaselineAdapter.Name,
		"baselineWeight":  rollout.Status.BaselineWeight,
		"targetAdapter":   rollout.Spec.TargetAdapter.Name,
		"targetWeight":    rollout.Status.CurrentWeight,
		"targetSha256":    rollout.Spec.TargetAdapter.SHA256,
	}
	encoded, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return err
	}

	cm := &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{
			Name:      decisionConfigMapName(rollout),
			Namespace: rollout.Namespace,
		},
	}
	_, err = controllerutil.CreateOrUpdate(ctx, r.Client, cm, func() error {
		if cm.Annotations == nil {
			cm.Annotations = map[string]string{}
		}
		cm.Annotations["inference.networking.k8s.io/target-pool"] = rollout.Spec.PoolRef.Name
		cm.Annotations["engineroom.bhaskarjha.dev/decision-phase"] = string(rollout.Status.Phase)
		cm.Data = map[string]string{
			"routing-decision.json": string(encoded),
		}
		return controllerutil.SetControllerReference(rollout, cm, r.Scheme)
	})
	return err
}

func (r *AdapterRolloutReconciler) cleanupDecisionState(ctx context.Context, rollout *engineroomv1alpha1.AdapterRollout) error {
	cm := &corev1.ConfigMap{}
	err := r.Get(ctx, types.NamespacedName{Name: decisionConfigMapName(rollout), Namespace: rollout.Namespace}, cm)
	if apierrors.IsNotFound(err) {
		return nil
	}
	if err != nil {
		return err
	}
	return r.Delete(ctx, cm)
}

func setCondition(conditions *[]metav1.Condition, condType string, status metav1.ConditionStatus, reason, msg string) {
	meta.SetStatusCondition(conditions, metav1.Condition{
		Type:    condType,
		Status:  status,
		Reason:  reason,
		Message: msg,
	})
}

// SetupWithManager registers the reconciler with controller-runtime.
func (r *AdapterRolloutReconciler) SetupWithManager(mgr ctrl.Manager) error {
	return ctrl.NewControllerManagedBy(mgr).
		For(&engineroomv1alpha1.AdapterRollout{}).
		Owns(&corev1.ConfigMap{}).
		Complete(r)
}
