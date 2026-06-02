variable "project_id" {
  type        = string
  description = "Personal GCP project ID for timed GKE L4 verification runs"
}

variable "region" {
  type        = string
  default     = "asia-south1"
  description = "GCP region"
}

variable "zone" {
  type        = string
  default     = "asia-south1-a"
  description = "GCP zone for zonal GKE Standard L4 node pool"
}

variable "run_id" {
  type        = string
  default     = "dev01"
  description = "Short unique run identifier for billing export filtering and teardown verification"
  validation {
    condition     = can(regex("^[a-z0-9]{3,12}$", var.run_id))
    error_message = "run_id must be 3 to 12 lowercase alphanumeric characters"
  }
}

variable "gke_mode" {
  type        = string
  default     = "standard"
  description = "Cluster mode: 'standard' (scale-to-zero L4 node pool) or 'autopilot' (L4 GPU compute class)"
  validation {
    condition     = contains(["standard", "autopilot"], var.gke_mode)
    error_message = "gke_mode must be standard or autopilot"
  }
}

variable "min_l4_nodes" {
  type        = number
  default     = 0
  description = "Minimum L4 nodes in Standard mode (0 ensures scale-to-zero between runs)"
}

variable "max_l4_nodes" {
  type        = number
  default     = 2
  description = "Maximum L4 nodes for KEDA autoscaling tests"
}

variable "use_spot_l4" {
  type        = bool
  default     = true
  description = "Prefer Spot g2-standard-4 L4 instances for bounded timed runs"
}
