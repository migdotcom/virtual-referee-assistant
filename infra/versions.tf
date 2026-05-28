terraform {
  required_version = ">= 1.5"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
  # State is local for now (simple to recreate in any account). Productionize
  # to a GCS backend per-customer when desired:
  #   backend "gcs" { bucket = "<state-bucket>" prefix = "vra" }
}

provider "google" {
  project = var.project_id
  region  = var.region
}
