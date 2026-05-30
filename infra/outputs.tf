output "runtime_service_account" {
  description = "SA the pipeline + Cloud Run run as."
  value       = google_service_account.runtime.email
}

output "data_bucket" {
  description = "GCS bucket for clips, rule index, and outputs."
  value       = google_storage_bucket.data.name
}

output "pubsub_topic" {
  description = "Topic validated calls are published to."
  value       = google_pubsub_topic.validated_calls.name
}

output "pubsub_subscription" {
  description = "Coaches-view subscription."
  value       = google_pubsub_subscription.coaches_view.name
}

output "artifact_registry" {
  description = "Docker repo path for the image."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}"
}

output "hitl_url" {
  description = "Live HITL console URL (empty until deploy_cloud_run = true)."
  value       = var.deploy_cloud_run ? google_cloud_run_v2_service.hitl[0].uri : ""
}

output "pipeline_job" {
  description = "Cloud Run Job name for analysing clips (empty until deploy_pipeline_job = true)."
  value       = var.deploy_pipeline_job ? google_cloud_run_v2_job.pipeline[0].name : ""
}
