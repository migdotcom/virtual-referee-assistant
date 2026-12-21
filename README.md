# Virtual Referee Assistant (VRA)

A jiu-jitsu video review prototype. Falcon flags regions for inspection. A referee reviews the annotated frame, reasoning and available rule citations before any call reaches coaches.

![Virtual Referee architecture: detection, reasoning and referee review](https://raw.githubusercontent.com/migdotcom/migdotcom/main/architecture/referee.svg)

[Run the offline review test](https://github.com/migdotcom/migdotcom/blob/main/projects/referee.md#replay-the-review-test) with synthetic drafts and in-memory substitutes for storage and publication. It checks the review process, not foul-detection accuracy.

## How a call moves through the system

Falcon runs locally with MLX or in a cloud container with PyTorch. Candidate frames go to Gemma locally or Gemini on Vertex AI in cloud mode. Both paths use the same review contract.

```
clip → perception (Falcon) → tracking (Person A vs B)
     → foul candidate → reasoning (Gemma or Gemini) + RAG (IBJJF rules)
     → FoulDraft (annotated snapshot, rule cite, confidence)
     → HITL ref approval → ValidatedCall
     → Pub/Sub → consumer (coaches view)
```

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the layer-by-layer map.

## Quickstart

```bash
# 1. Install (pick your runtime)
make install-local     # Apple Silicon development (MLX)
make install-falcon    # install Falcon separately on Apple Silicon
# or
make install-cloud     # GCP deployment (Vertex + Pub/Sub)

# 2. Configure
cp .env.example .env    # set VRA_RUNTIME=local or VRA_RUNTIME=cloud

# 3. Build the rule index for RAG (one-shot)
make ingest-rules

# 4. Local perception experiment: place a clip in data/clips/, then run:
make spike              # can Gemma reason the foul from Falcon's output?
```

## Design rules (non-negotiable)

- **KISS** — as simple as possible to do the job, no simpler.
- **"Best part is no part"** — remove parts before optimizing them; second-best is best-practice. No lazy shortcuts.
- **Build to sell** — golden-standard practices throughout (lockfile, CI, tests, clean provenance).

## Layout

| Path | Role |
|---|---|
| `vra/perception/` | Falcon: detect/segment + Person A/B tracking |
| `vra/reasoning/` | Gemma or Gemini: visual reasoning + position→rule mapping |
| `vra/knowledge/` | RAG over the IBJJF rulebook PDFs |
| `vra/fouls/` | Foul detectors (reaping, out-of-bounds) |
| `vra/report/` | The artifact: schema, annotation, evidence package |
| `vra/hitl/` | Ref-tablet approval server |
| `vra/events/` | Pub/Sub publisher + consumers |
| `vra/pipeline.py` | Orchestrates the whole thread |
| `third_party/` | Vendored fork glue (pinned commit, see PROVENANCE) |
| `spikes/` | Phase 0 perception go/no-go |
