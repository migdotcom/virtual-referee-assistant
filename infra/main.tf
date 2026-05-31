# VRA infrastructure. Everything the system needs in a GCP project, declared
# once and reproducible in ANY account with `terraform apply -var project_id=...`.
#
# Shared-project safety: API enablement uses disable_on_destroy=false and
# disable_dependent_services=false so `terraform destroy` of VRA never tears down
# APIs other workloads in the same project rely on. All resources are namespaced
# with var.name_prefix.

locals {
  apis = [
    "aiplatform.googleapis.com", # Gemini reasoning + embeddings
    "pubsub.googleapis.com",     # distribution bus
    "run.googleapis.com",        # HITL console + consumers
    "storage.googleapis.com",    # clips, rule index, outputs
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
  ]
}

resource "google_project_service" "apis" {
  for_each                   = toset(local.apis)
  service                    = each.value
  disable_on_destroy         = false
  disable_dependent_services = false
}

# ── Runtime identity ──────────────────────────────────────────────────────────

resource "google_service_account" "runtime" {
  account_id   = "${var.name_prefix}-runtime"
  display_name = "VRA runtime (Cloud Run / pipeline)"
  depends_on   = [google_project_service.apis]
}

# Least-privilege-ish project roles: call Vertex, publish + consume events.
resource "google_project_iam_member" "runtime_roles" {
  for_each = toset([
    "roles/aiplatform.user",
    "roles/pubsub.publisher",
    "roles/pubsub.subscriber",
  ])
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.runtime.email}"
}

# ── Storage ─────────────────────────────────────────────────────────────────

resource "google_storage_bucket" "data" {
  name                        = "${var.project_id}-${var.name_prefix}"
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = false
  depends_on                  = [google_project_service.apis]
}

resource "google_storage_bucket_iam_member" "runtime_bucket" {
  bucket = google_storage_bucket.data.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.runtime.email}"
}

# ── Event bus ─────────────────────────────────────────────────────────────────

resource "google_pubsub_topic" "validated_calls" {
  name       = "${var.name_prefix}-validated-calls"
  depends_on = [google_project_service.apis]
}

resource "google_pubsub_subscription" "coaches_view" {
  name  = "${var.name_prefix}-coaches-view"
  topic = google_pubsub_topic.validated_calls.id

  ack_deadline_seconds       = 30
  message_retention_duration = "86400s" # 1 day
}

# ── Image registry ────────────────────────────────────────────────────────────

resource "google_artifact_registry_repository" "images" {
  repository_id = var.name_prefix
  location      = var.region
  format        = "DOCKER"
  description   = "VRA container images"
  depends_on    = [google_project_service.apis]
}

# ── Serving (optional; flip deploy_cloud_run after the image exists) ───────────

resource "google_cloud_run_v2_service" "hitl" {
  count    = var.deploy_cloud_run ? 1 : 0
  name     = "${var.name_prefix}-hitl"
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    service_account = google_service_account.runtime.email
    containers {
      image = var.image
      ports {
        container_port = 8080
      }
      env {
        name  = "VRA_RUNTIME"
        value = "cloud"
      }
      env {
        name  = "VRA_GCP_PROJECT"
        value = var.project_id
      }
      env {
        name  = "VRA_GCP_REGION"
        value = var.region
      }
      env {
        name  = "VRA_PUBSUB_TOPIC"
        value = google_pubsub_topic.validated_calls.name
      }
    }
  }
  depends_on = [google_project_service.apis]
}

resource "google_cloud_run_v2_service_iam_member" "public" {
  count    = var.deploy_cloud_run && var.allow_unauthenticated ? 1 : 0
  location = var.region
  name     = google_cloud_run_v2_service.hitl[0].name
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# ── Pipeline job (Falcon torch + Gemini, in-process; scale-to-zero) ────────────

resource "google_cloud_run_v2_job" "pipeline" {
  count        = var.deploy_pipeline_job ? 1 : 0
  name         = "${var.name_prefix}-pipeline"
  location     = var.region
  launch_stage = "BETA" # GPU on Cloud Run Jobs

  template {
    template {
      service_account = google_service_account.runtime.email
      timeout         = "3600s"
      max_retries     = 0

      # Falcon's attention is Triton/FlexAttention (GPU-only) → one NVIDIA L4.
      # No zonal redundancy = cheaper + more schedulable for a batch job.
      gpu_zonal_redundancy_disabled = true
      node_selector {
        accelerator = "nvidia-l4"
      }

      containers {
        image = var.pipeline_image
        # Cloud Run GPU requires >= 4 cpu and >= 16Gi memory.
        resources {
          limits = {
            cpu              = "8"
            memory           = "32Gi"
            "nvidia.com/gpu" = "1"
          }
        }
        env {
          name  = "VRA_RUNTIME"
          value = "cloud"
        }
        # The job runs on an L4 — tell Falcon to use it (default is cpu, which
        # can't run Falcon's CUDA-only FlexAttention kernels).
        env {
          name  = "VRA_FALCON_DEVICE"
          value = "cuda"
        }
        # Reasoning model (Gemini 2.5 Pro + thinking) made explicit in IaC.
        env {
          name  = "VRA_GEMINI_MODEL"
          value = "gemini-2.5-pro"
        }
        env {
          name  = "VRA_GEMINI_THINKING_BUDGET"
          value = "-1"
        }
        env {
          name  = "VRA_GEMINI_MAX_OUTPUT_TOKENS"
          value = "4096"
        }
        env {
          name  = "VRA_GCP_PROJECT"
          value = var.project_id
        }
        env {
          name  = "VRA_GCP_REGION"
          value = var.region
        }
        env {
          name  = "VRA_GCS_BUCKET"
          value = google_storage_bucket.data.name
        }
        env {
          name  = "VRA_PUBSUB_TOPIC"
          value = google_pubsub_topic.validated_calls.name
        }
      }
    }
  }
  depends_on = [google_project_service.apis]
}
