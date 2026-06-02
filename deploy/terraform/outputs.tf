output "cluster_name" {
  value = google_container_cluster.engineroom.name
}

output "cluster_location" {
  value = google_container_cluster.engineroom.location
}

output "gke_mode" {
  value = var.gke_mode
}

output "run_id" {
  value = var.run_id
}
