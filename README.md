# Virtual Referee Assistant (VRA)

A VAR-style **agentic officiating brain for jiu-jitsu**. It watches a roll, flags a
potential foul, reasons about it against the IBJJF ruleset, drafts a call with an
annotated snapshot + rule citation + confidence, hands it to a human referee for
one-tap validation, then fans the *validated* decision out over GCP Pub/Sub.

Built on the **Falcon Perception** (segmentation) + **Gemma 4** (reasoning) pipeline,
wrapped behind a clean runtime seam so the same code runs locally on Apple Silicon
(MLX) for development and on **Vertex AI** for the deployable product.

## The thread (v1 = one foul, one clip, end-to-end)

```
clip → perception (Falcon) → tracking (Person A vs B)
     → foul candidate → reasoning (Gemma) + RAG (IBJJF rules)
     → FoulDraft (annotated snapshot, rule cite, confidence)
     → HITL ref approval → ValidatedCall
     → Pub/Sub → consumer (coaches view)
```

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the layer-by-layer map.

## Quickstart

```bash
# 1. Install (pick your runtime)
make install-local     # Apple Silicon dev (MLX + Falcon)
# or
make install-cloud     # GCP deployment (Vertex + Pub/Sub)

# 2. Configure
cp .env.example .env    # set VRA_RUNTIME=local|vertex

# 3. Build the rule index for RAG (one-shot)
make ingest-rules

# 4. Phase 0 gate — drop a clip in data/clips/, then:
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
| `vra/reasoning/` | Gemma: visual reasoning + position→rule mapping |
| `vra/knowledge/` | RAG over the IBJJF rulebook PDFs |
| `vra/fouls/` | Foul detectors (reaping, out-of-bounds) |
| `vra/report/` | The artifact: schema, annotation, evidence package |
| `vra/hitl/` | Ref-tablet approval server |
| `vra/events/` | Pub/Sub publisher + consumers |
| `vra/pipeline.py` | Orchestrates the whole thread |
| `third_party/` | Vendored fork glue (pinned commit, see PROVENANCE) |
| `spikes/` | Phase 0 perception go/no-go |
