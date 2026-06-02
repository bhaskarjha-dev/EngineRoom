terraform {
  required_version = ">= 1.12.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.31"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  common_labels = {
    project  = "engineroom"
    run_id   = var.run_id
    managed  = "opentofu"
    gke_mode = var.gke_mode
  }
}

resource "google_compute_network" "engineroom" {
  name                    = "engineroom-vpc-${var.run_id}"
  auto_create_subnetworks = false
}

resource "google_compute_subnetwork" "engineroom" {
  name          = "engineroom-sub-${var.run_id}"
  ip_cidr_range = "10.24.0.0/20"
  region        = var.region
  network       = google_compute_network.engineroom.id

  secondary_ip_range {
    range_name    = "pods"
    ip_cidr_range = "10.48.0.0/16"
  }
  secondary_ip_range {
    range_name    = "services"
    ip_cidr_range = "10.64.0.0/20"
  }
}

resource "google_service_account" "node_sa" {
  account_id   = "er-gke-${var.run_id}"
  display_name = "EngineRoom GKE Least-Privilege Node SA (${var.run_id})"
}

resource "google_project_iam_member" "node_log_writer" {
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.node_sa.email}"
}

resource "google_project_iam_member" "node_metric_writer" {
  project = var.project_id
  role    = "roles/monitoring.metricWriter"
  member  = "serviceAccount:${google_service_account.node_sa.email}"
}

resource "google_project_iam_member" "node_ar_reader" {
  project = var.project_id
  role    = "roles/artifactregistry.reader"
  member  = "serviceAccount:${google_service_account.node_sa.email}"
}

resource "google_container_cluster" "engineroom" {
  name                = "engineroom-${var.run_id}"
  location            = var.gke_mode == "autopilot" ? var.region : var.zone
  deletion_protection = false

  enable_autopilot         = var.gke_mode == "autopilot" ? true : null
  initial_node_count       = var.gke_mode == "standard" ? 1 : null
  remove_default_node_pool = var.gke_mode == "standard" ? true : null

  release_channel {
    channel = "REGULAR"
  }

  network    = google_compute_network.engineroom.id
  subnetwork = google_compute_subnetwork.engineroom.id

  ip_allocation_policy {
    cluster_secondary_range_name  = "pods"
    services_secondary_range_name = "services"
  }

  gateway_api_config {
    channel = "CHANNEL_STANDARD"
  }

  workload_identity_config {
    workload_pool = "${var.project_id}.svc.id.goog"
  }

  resource_labels = local.common_labels
}

resource "google_container_node_pool" "cpu_system" {
  count    = var.gke_mode == "standard" ? 1 : 0
  name     = "cpu-system"
  location = var.zone
  cluster  = google_container_cluster.engineroom.name

  autoscaling {
    min_node_count = 1
    max_node_count = 2
  }

  node_config {
    machine_type    = "e2-standard-4"
    service_account = google_service_account.node_sa.email
    oauth_scopes    = ["https://www.googleapis.com/auth/cloud-platform"]
    labels          = local.common_labels
    shielded_instance_config {
      enable_secure_boot = true
    }
  }
}

resource "google_container_node_pool" "gpu_l4" {
  count    = var.gke_mode == "standard" ? 1 : 0
  name     = "gpu-l4-pool"
  location = var.zone
  cluster  = google_container_cluster.engineroom.name

  autoscaling {
    min_node_count = var.min_l4_nodes
    max_node_count = var.max_l4_nodes
  }

  node_config {
    machine_type    = "g2-standard-4"
    spot            = var.use_spot_l4
    service_account = google_service_account.node_sa.email
    oauth_scopes    = ["https://www.googleapis.com/auth/cloud-platform"]
    labels = merge(local.common_labels, {
      "cloud.google.com/gke-accelerator" = "nvidia-l4"
    })

    guest_accelerator {
      type  = "nvidia-l4"
      count = 1
      gpu_driver_installation_config {
        gpu_driver_version = "DEFAULT"
      }
    }

    shielded_instance_config {
      enable_secure_boot = true
    }
  }
}
