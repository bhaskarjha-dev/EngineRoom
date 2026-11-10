# ADR-0006: OpenTofu-Compatible Terraform for GKE Standard L4 and Autopilot Modes

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

The GKE platform layer must run cleanly in timed cloud verification sessions using either a zonal GKE Standard L4 node pool that scales to zero between runs or a GKE Autopilot GPU compute-class deployment, while staying verifiable offline in CI without cloud credentials.

## Decision

1. Write `deploy/terraform/` in the OpenTofu-compatible subset of Terraform HCL (`>= 1.12.0`, tested with OpenTofu).
2. Default `var.gke_mode = "standard"` to provision a Regular-channel zonal cluster (`1.36+`) with a scale-to-zero `g2-standard-4` (`nvidia-l4`) GPU node pool, while supporting `var.gke_mode = "autopilot"` for Autopilot GPU workloads (`nvidia-l4` compute class) via the same module interface and `run_id` cost labels.
3. Gate every Terraform change in CI with `tofu fmt -check`, `tofu validate`, and mock-provider `tofu test` suites (`tests/gke_l4.tftest.hcl`), and always pair live cloud runs with `make down && make audit`.

## Consequences

- Zero drift between CI IaC checks and timed GKE L4 verification runs.
