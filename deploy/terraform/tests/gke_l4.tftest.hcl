mock_provider "google" {}

variables {
  project_id = "engineroom-mock-proj"
  region     = "asia-south1"
  zone       = "asia-south1-a"
  run_id     = "ci01"
}

run "standard_scale_to_zero_l4_pool" {
  command = plan

  variables {
    gke_mode     = "standard"
    min_l4_nodes = 0
    max_l4_nodes = 2
  }

  assert {
    condition     = google_container_cluster.engineroom.location == "asia-south1-a"
    error_message = "Standard cluster must stay zonal to keep control-plane and L4 traffic local"
  }

  assert {
    condition     = length(google_container_node_pool.gpu_l4) == 1
    error_message = "Standard mode must provision one L4 GPU node pool"
  }

  assert {
    condition     = google_container_node_pool.gpu_l4[0].autoscaling[0].min_node_count == 0
    error_message = "L4 GPU pool must scale to zero when idle"
  }

  assert {
    condition     = google_container_cluster.engineroom.resource_labels["run_id"] == "ci01"
    error_message = "Cluster labels must carry run_id for billing export filtering"
  }
}

run "autopilot_l4_mode" {
  command = plan

  variables {
    gke_mode = "autopilot"
  }

  assert {
    condition     = google_container_cluster.engineroom.enable_autopilot == true
    error_message = "Autopilot mode must enable GKE Autopilot"
  }

  assert {
    condition     = length(google_container_node_pool.gpu_l4) == 0
    error_message = "Autopilot mode must not create explicit node pools"
  }
}
