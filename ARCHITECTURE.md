# Architecture

The system is a four-layer agentic loop matching the spec, built as a **tracer
bullet**: every layer exists and is wired end-to-end, but scoped to one foul / one
clip / one consumer in v1. Width (more fouls, live cameras, more endpoints) is added
later onto a proven thread.

## The runtime seam (the one abstraction that earns its keep)

`vra.pipeline` only ever talks to two interfaces:

- `vra.perception.base.PerceptionClient` — `detect(image, query) -> [Detection]`
- `vra.reasoning.base.ReasoningClient` — `reason(image, prompt) -> str`

A factory (`get_perception_client()` / `get_reasoning_client()`) reads
`VRA_RUNTIME` and returns either:

| RUNTIME | Perception | Reasoning | Use |
|---|---|---|---|
| `local` | `mlx_client` (Falcon via MLX) | `mlx_client` (Gemma via mlx_vlm) | dev on Apple Silicon |
| `cloud` | `torch_client` (Falcon via torch, in-container) | `vertex_client` (Gemini via Vertex) | the deployable product |

**Write the pipeline once, run it both places.** No double build.

**Where Falcon runs (decided):** there is no managed Falcon service, so on `cloud`
Falcon runs **in-process via torch inside our own container** — CPU-first, no extra
service, no network hop. The pipeline is packaged as a **Cloud Run Job** (scale to
zero: billed only while a clip is being analysed). If/when live real-time is needed,
Falcon is promoted to a warm Cloud Run **GPU service** by flipping config
(`falcon_device=cuda`) and pointing `torch_client` at it — the `PerceptionClient`
seam absorbs the change. Reasoning stays managed Gemini either way.

## Layers

### 1. Perception (`vra/perception/`) — Falcon
Open-vocab segmentation → `Detection` (bbox, mask, confidence). `tracking.py` assigns
stable `track_id`s across frames (IoU greedy match) so the agent can say "Person A"
vs "Person B" — the spec's occlusion/entanglement requirement.

> **Known limit:** Falcon gives masks/boxes, **not 3D joint angles**. Whether that's
> enough to judge *reaping* (heel/knee vs hip + midline) is exactly what the Phase 0
> spike decides. If not: add a pose model *then*, or ship out-of-bounds first.

### 2. Reasoning (`vra/reasoning/`) — Gemma
Ingests frame + Falcon metadata, maps physical position to the ruleset, produces the
limb-state description + rationale + confidence. Prompts live in `prompts.py`.

### 3. Knowledge / RAG (`vra/knowledge/`)
IBJJF PDFs → chunk → embed → local vector index (`store.py`). `retrieve.py` pulls the
relevant rule passage so the draft cites chapter and verse. KISS for v1: a local
file-based cosine index — no managed Vector Search infra to stand up. Embeddings are
swappable (local sentence-transformers ↔ Vertex).

### Domain: Fouls (`vra/fouls/`)
A `FoulDetector` turns perception output into a *candidate* foul (cheap geometric
trigger), which the reasoning layer then confirms/denies against the rules. v1:
`reaping` (flagship) + `out_of_bounds` (safe fallback).

### The artifact (`vra/report/`)
`schema.py` defines `FoulDraft` (pre-validation) and `ValidatedCall` (post-HITL).
`annotate.py` draws circles/arrows; `build.py` assembles the evidence package.

### 4. HITL (`vra/hitl/`)
FastAPI server pushes the draft to a mat-side page; the ref approves/rejects/amends
and signs. Output: `ValidatedCall`.

### 4. Distribution (`vra/events/`)
`publisher.py` publishes the `ValidatedCall` to Pub/Sub. `consumers/coaches_view.py`
is the one v1 subscriber. Scoreboard + broadcast feeds are later consumers on the
same bus.

## Vendored glue
`third_party/gemma4_visual_agent/` holds the upstream Falcon/Gemma call patterns
(pinned commit). Our `mlx_client`s **adapt** these calls — we don't import the module
(it pulls in Gradio at import time). See `third_party/.../PROVENANCE.md`.
