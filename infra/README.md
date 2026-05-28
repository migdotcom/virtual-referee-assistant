# VRA Infrastructure (Terraform)

Stands the whole system up in **any** GCP account. Because reasoning uses managed
Gemini (no model to host), this is the *entire* footprint:

- Enabled APIs: Vertex AI, Pub/Sub, Cloud Run, Storage, Artifact Registry, Cloud Build
- A runtime service account + least-privilege roles
- A GCS bucket (`<project>-vra`) for clips / rule index / outputs
- A Pub/Sub topic (`vra-validated-calls`) + subscription (`vra-coaches-view`)
- An Artifact Registry Docker repo (`vra`)
- *(optional)* a Cloud Run service for the HITL console

## Recreate in a new account — 3 steps

```bash
cd infra
cp terraform.tfvars.example terraform.tfvars     # set project_id (+ region)

# 1. Infra only (no image yet)
terraform init
terraform apply

# 2. Build + push the image (from repo root)
cd .. && make image

# 3. Deploy the console
cd infra && terraform apply \
  -var deploy_cloud_run=true \
  -var image="$(terraform output -raw artifact_registry)/vra:latest"
```

Then build the rule index once: `make ingest-rules` (writes to the bucket).

## Safety notes
- API enablement is `disable_on_destroy = false` — `terraform destroy` won't pull
  APIs out from under other workloads in a shared project.
- All resources are prefixed (`var.name_prefix`, default `vra`) to avoid collisions.
- State is local by default; switch to a GCS backend (see `versions.tf`) per customer.
