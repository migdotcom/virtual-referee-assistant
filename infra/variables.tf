variable "project_id" {
  type        = string
  description = "Target GCP project. This is the ONLY required value to stand VRA up in a new account."
}

variable "region" {
  type        = string
  description = "Region for regional resources (bucket, AR repo, Cloud Run)."
  default     = "us-central1"
}

variable "name_prefix" {
  type        = string
  description = "Prefix for all VRA resources, so they namespace cleanly in a shared project."
  default     = "vra"
}

variable "deploy_cloud_run" {
  type        = bool
  description = "Deploy the HITL ref console to Cloud Run. Leave false on first apply (no image yet); flip true after the image is built+pushed."
  default     = false
}

variable "image" {
  type        = string
  description = "Full image ref for the Cloud Run service (set when deploy_cloud_run = true)."
  default     = ""
}

variable "allow_unauthenticated" {
  type        = bool
  description = "Allow public access to the HITL console (demo). Keep false for real deployments."
  default     = false
}

variable "deploy_pipeline_job" {
  type        = bool
  description = "Create the Cloud Run Job that runs the Falcon+Gemini pipeline over a clip."
  default     = false
}

variable "pipeline_image" {
  type        = string
  description = "Full image ref for the pipeline Job (the Falcon-bearing image)."
  default     = ""
}
