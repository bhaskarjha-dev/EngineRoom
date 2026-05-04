// Package v1alpha1 contains API Schema definitions for engineroom.bhaskarjha.dev/v1alpha1.
// +kubebuilder:object:generate=true
// +groupName=engineroom.bhaskarjha.dev
package v1alpha1

import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
)

var (
	// GroupVersion is group version used to register these objects.
	GroupVersion = schema.GroupVersion{Group: "engineroom.bhaskarjha.dev", Version: "v1alpha1"}

	// SchemeBuilder is used to add go types to the GroupVersionKind scheme.
	SchemeBuilder = runtime.NewSchemeBuilder(func(s *runtime.Scheme) error {
		s.AddKnownTypes(GroupVersion, &AdapterRollout{}, &AdapterRolloutList{})
		metav1.AddToGroupVersion(s, GroupVersion)
		return nil
	})

	// AddToScheme adds the types in this group-version to the given scheme.
	AddToScheme = SchemeBuilder.AddToScheme
)

// RolloutPhase captures the decision-only lifecycle phase of an AdapterRollout.
type RolloutPhase string

const (
	PhasePending    RolloutPhase = "Pending"
	PhaseValidating RolloutPhase = "Validating"
	PhaseCanary     RolloutPhase = "Canary"
	PhasePromoted   RolloutPhase = "Promoted"
	PhaseRolledBack RolloutPhase = "RolledBack"
	PhaseFailed     RolloutPhase = "Failed"
)

// AdapterRef identifies an immutable adapter artifact registered in MLflow.
type AdapterRef struct {
	Name    string `json:"name"`
	Version string `json:"version"`
	SHA256  string `json:"sha256"`
}

// PoolRef identifies the Gateway API InferencePool target whose routing config reflects decisions.
type PoolRef struct {
	Name      string `json:"name"`
	Namespace string `json:"namespace,omitempty"`
}

// HoldoutGateSpec configures the evaluation gate parameters required before promotion.
type HoldoutGateSpec struct {
	SuiteName     string  `json:"suiteName"`
	MinScoreDelta float64 `json:"minScoreDelta"`
	MinCILow      float64 `json:"minCiLow"`
}

// SLOGateSpec configures Sloth multi-window error-budget burn-rate limits.
type SLOGateSpec struct {
	MaxFastBurnRate float64 `json:"maxFastBurnRate"`
	MaxSlowBurnRate float64 `json:"maxSlowBurnRate"`
	MaxP95TTFTMs    float64 `json:"maxP95TtftMs"`
}

// AdapterRolloutSpec defines the desired state of AdapterRollout.
type AdapterRolloutSpec struct {
	BaseModel       string          `json:"baseModel"`
	PoolRef         PoolRef         `json:"poolRef"`
	RegistryURI     string          `json:"registryUri"`
	BaselineAdapter AdapterRef      `json:"baselineAdapter"`
	TargetAdapter   AdapterRef      `json:"targetAdapter"`
	CanarySteps     []int32         `json:"canarySteps"`
	MinRequests     int64           `json:"minRequests"`
	MinStepDuration metav1.Duration `json:"minStepDuration"`
	HoldoutGate     HoldoutGateSpec `json:"holdoutGate"`
	SLOGate         SLOGateSpec     `json:"sloGate"`
}

// AdapterRolloutStatus defines the observed decision state written by the controller.
type AdapterRolloutStatus struct {
	Phase               RolloutPhase       `json:"phase,omitempty"`
	CurrentWeight       int32              `json:"currentWeight"`
	BaselineWeight      int32              `json:"baselineWeight"`
	StepIndex           int                `json:"stepIndex"`
	StepStartedAt       *metav1.Time       `json:"stepStartedAt,omitempty"`
	ObservedRequests    int64              `json:"observedRequests"`
	HoldoutPassed       bool               `json:"holdoutPassed"`
	FastBurnRate        float64            `json:"fastBurnRate"`
	SlowBurnRate        float64            `json:"slowBurnRate"`
	ObservedP95TTFTMs   float64            `json:"observedP95TtftMs"`
	ActiveAdapterDigest string             `json:"activeAdapterDigest,omitempty"`
	Reason              string             `json:"reason,omitempty"`
	Conditions          []metav1.Condition `json:"conditions,omitempty"`
}

// AdapterRollout is the Schema for decision-only LoRA rollout governance.
type AdapterRollout struct {
	metav1.TypeMeta   `json:",inline"`
	metav1.ObjectMeta `json:"metadata,omitempty"`

	Spec   AdapterRolloutSpec   `json:"spec,omitempty"`
	Status AdapterRolloutStatus `json:"status,omitempty"`
}

// DeepCopyInto copies AdapterRollout fields into out.
func (in *AdapterRollout) DeepCopyInto(out *AdapterRollout) {
	*out = *in
	out.TypeMeta = in.TypeMeta
	in.ObjectMeta.DeepCopyInto(&out.ObjectMeta)
	in.Spec.DeepCopyInto(&out.Spec)
	in.Status.DeepCopyInto(&out.Status)
}

// DeepCopy creates a new deep copy of AdapterRollout.
func (in *AdapterRollout) DeepCopy() *AdapterRollout {
	if in == nil {
		return nil
	}
	out := new(AdapterRollout)
	in.DeepCopyInto(out)
	return out
}

// DeepCopyObject implements runtime.Object.
func (in *AdapterRollout) DeepCopyObject() runtime.Object {
	if c := in.DeepCopy(); c != nil {
		return c
	}
	return nil
}

// DeepCopyInto copies AdapterRolloutSpec fields into out.
func (in *AdapterRolloutSpec) DeepCopyInto(out *AdapterRolloutSpec) {
	*out = *in
	if in.CanarySteps != nil {
		out.CanarySteps = make([]int32, len(in.CanarySteps))
		copy(out.CanarySteps, in.CanarySteps)
	}
}

// DeepCopyInto copies AdapterRolloutStatus fields into out.
func (in *AdapterRolloutStatus) DeepCopyInto(out *AdapterRolloutStatus) {
	*out = *in
	if in.StepStartedAt != nil {
		inVal, outVal := &in.StepStartedAt, &out.StepStartedAt
		*outVal = (*inVal).DeepCopy()
	}
	if in.Conditions != nil {
		out.Conditions = make([]metav1.Condition, len(in.Conditions))
		for i := range in.Conditions {
			in.Conditions[i].DeepCopyInto(&out.Conditions[i])
		}
	}
}

// AdapterRolloutList contains a list of AdapterRollout.
type AdapterRolloutList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []AdapterRollout `json:"items"`
}

// DeepCopyInto copies AdapterRolloutList fields into out.
func (in *AdapterRolloutList) DeepCopyInto(out *AdapterRolloutList) {
	*out = *in
	out.TypeMeta = in.TypeMeta
	in.ListMeta.DeepCopyInto(&out.ListMeta)
	if in.Items != nil {
		out.Items = make([]AdapterRollout, len(in.Items))
		for i := range in.Items {
			in.Items[i].DeepCopyInto(&out.Items[i])
		}
	}
}

// DeepCopy creates a new deep copy of AdapterRolloutList.
func (in *AdapterRolloutList) DeepCopy() *AdapterRolloutList {
	if in == nil {
		return nil
	}
	out := new(AdapterRolloutList)
	in.DeepCopyInto(out)
	return out
}

// DeepCopyObject implements runtime.Object.
func (in *AdapterRolloutList) DeepCopyObject() runtime.Object {
	if c := in.DeepCopy(); c != nil {
		return c
	}
	return nil
}

// Register types via SchemeBuilder above.
