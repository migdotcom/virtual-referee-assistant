# Roadmap

Strategy: **tracer bullet first** (one foul, one clip, end-to-end), then width.
Each phase is PR-sized. KISS / "best part is no part" / build-to-sell throughout.

## Done

- ✅ **Scaffold** — all four layers wired, 14 tests green, ruff + GitHub Actions CI.
- ✅ **IaC + container** — Terraform (project-parameterized, shared-project-safe),
  slim Docker image, live HITL console on Cloud Run. Reproducible in any GCP
  account with one variable. Proven on `data-driven-eng-dev`.

## Next

- ✅ **Phase A — Cloud model clients.** Gemini-via-Vertex `ReasoningClient`
  implemented + proven against live Vertex. Runtime seam renamed `vertex → cloud`
  (= torch Falcon in-container + Gemini). **Falcon decision made:** runs in-process
  via torch inside a **Cloud Run Job**, CPU-first, scale-to-zero; promote to a warm
  Cloud Run GPU service only when live real-time demands it. `torch_client`
  implemented against Falcon's torch API (not yet run — needs the pipeline image).
  *Remaining for the run:* build the Falcon-bearing pipeline image + a Cloud Run
  Job Terraform resource, then the spike (needs footage).
- **Phase B — Perception spike (Phase 0 gate).** Go/no-go: can Gemini resolve the
  reaping geometry from Falcon masks + frame? Needs footage in `data/clips/`.
- **Phase C — Full thread on one clip.** clip → perception → foul trigger →
  reasoning → `FoulDraft` → HITL approve → Pub/Sub → coaches consumer.
- **Phase D — RAG citations.** Ingest the IBJJF PDFs to the bucket; drafts cite
  the rule.
- **Phase E — Cost & Observability dashboard.** *(see milestone below)*
- **Phase F — Hardening.** IAP / restricted invoker on the console, secrets,
  prod readiness, error budgets.
- **Phase G — Width.** More fouls, live/multi-camera, scoreboard + broadcast
  consumers on the same Pub/Sub bus.
- **Phase H — Sovereign tier.** Self-hosted open Gemma for customers needing
  data-residency / offline (swap behind the `ReasoningClient` seam).

---

## Milestone — Cost & Observability Dashboard  *(deferred; do not build yet)*

**Goal:** always-on visibility into VRA spend and health, so cost never surprises
us and we can price the product with real per-inference numbers.

**Prerequisite:** label every Terraform resource `app=vra` (and `env=...`) so
spend can be isolated in this **shared** GCP project.

**Scope:**
- **Billing export → BigQuery**, then a **Looker Studio** (or Cloud Monitoring)
  dashboard filtered by the `app=vra` label.
- **Spend breakdown by service**: Vertex/Gemini (tokens + images), Cloud Run,
  Falcon compute, Storage, egress, Cloud Build.
- **Per-inference cost metric** — tokens/images per foul-check surfaced as a custom
  metric, so we know unit economics, not just totals.
- **Budgets + alerts** (`google_billing_budget`): daily and monthly thresholds
  with email/PubSub alerts.
- **Operational health** alongside cost: Cloud Run latency/error rate, Gemini call
  failures, pipeline throughput.

**Acceptance:** one dashboard URL showing VRA spend by service, continuously
updated, with at least one budget alert firing in a test.

**Why deferred:** real cost only starts once Phases A–C wire Gemini + Falcon, so
the dashboard has data to show. Building it before there's spend is premature
(no part before it's needed) — but the labeling prerequisite can land early so the
data is clean from day one.
