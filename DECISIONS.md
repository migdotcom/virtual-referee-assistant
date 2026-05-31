# Decision Log

Why the system is built the way it is — the trade-offs behind each choice, and
the alternatives we rejected. Newest at the bottom. (Lightweight ADR style:
*Decision → Why → Trade-off → Rejected alternatives*.)

This doubles as a teaching doc: if you want to understand *why* a piece exists,
it's here.

---

### D1 — Tracer-bullet scope: one foul, one clip, end-to-end (not breadth)
- **Decision:** Build every layer of the spec, but at width = 1 (one foul, one
  clip, one consumer), end-to-end, before adding more fouls/cameras/endpoints.
- **Why:** A thin thread that pierces all four layers proves the architecture and
  is demo-able. Breadth (many fouls, live cameras) is where projects stall.
- **Trade-off:** Early demo isn't feature-rich; some layers are stubs at first.
- **Rejected:** "Perception-only proof first" (too narrow); "full multi-foul live"
  (too broad, slow to first signal).

### D2 — Runtime seam: `PerceptionClient` / `ReasoningClient` interfaces + a factory
- **Decision:** The pipeline talks only to two abstract interfaces; a factory
  picks the concrete backend from `VRA_RUNTIME` (`local` = MLX on Apple Silicon,
  `cloud` = torch Falcon + Gemini).
- **Why:** Write the pipeline once, run it on a laptop *or* in the cloud with no
  rewrite. The abstraction is the one "part" that earns its keep.
- **Trade-off:** A little indirection; two implementations to maintain.
- **Rejected:** Hard-coding the cloud path (couldn't iterate locally) or building
  two separate codebases (double maintenance).

### D3 — Packaging: uv + pyproject.toml (hatchling)
- **Decision:** `uv` for env/locking, `pyproject.toml` (PEP 621) for everything,
  `hatchling` build backend.
- **Why:** One config file; a committed `uv.lock` = reproducible installs (the
  "build-to-sell" bar). uv is fast and standards-based.
- **Trade-off:** Newer tool; contributors must install uv.
- **Rejected:** `requirements.txt` (no lockfile), `setup.py` (legacy/executable),
  Poetry (heavier, own syntax), conda (overkill).

### D4 — Reasoning: managed Gemini (Vertex), not self-hosted Gemma — for v1
- **Decision:** Use managed Gemini via Vertex for reasoning. No model weights
  stored or hosted.
- **Why:** Deletes the hardest ops problem (GPU model hosting). Also makes
  "deploy to any GCP account" trivial — nothing to reproduce but API calls.
- **Trade-off:** Per-call cost + data leaves to Google's API (a concern for some
  customers); not the open model the spec named.
- **Rejected (kept in reserve):** Self-hosted open Gemma on Vertex — the future
  "sovereign tier" for data-residency/offline customers (swap behind D2's seam).

### D5 — Falcon runs in-process via torch, inside a Cloud Run Job (CPU-first)
- **Decision:** No managed Falcon exists, so it runs in our own container as a
  Cloud Run Job — CPU first, scale-to-zero (billed only while a clip runs).
- **Why:** One container, no extra service, no network hop, ~$0 idle. Matches our
  container/Terraform stack.
- **Trade-off:** CPU inference is slow (minutes); cold start pulls a ~2 GB image.
- **Rejected (for now):** GPU VM (idle cost + quota wait), dedicated GPU service
  (warm cost), Vertex custom endpoint (heavier). Promote to a warm GPU service
  later for live/real-time — the seam absorbs it.
- **Install trick:** `pip install torch` from the **CPU index first**, *then*
  falcon-perception — so its `torch>=2.11` is satisfied without the multi-GB CUDA
  build. (Falcon's `cu128` pin is project-local uv config, ignored for a dependency.)

- **⚠️ REVISED 2026-05-31 — Falcon is GPU-only.** First real run failed:
  `ModuleNotFoundError: triton`. Falcon's `model.py` implements attention with
  **Triton JIT + FlexAttention** = CUDA kernels with **no CPU code path**. So
  CPU-first is impossible for Falcon (not just slow). **New decision: run the
  pipeline Job on an NVIDIA L4 GPU via Cloud Run** (per-second billing, scale to
  zero → ~5–10¢/run; project has L4 quota). The CPU-torch install trick is reverted
  — we now let Falcon pull its default **CUDA** torch, which bundles Triton. Image
  grows to ~6 GB (only the on-demand Job; the HITL service image stays slim).
  Fallback if Cloud Run GPU quota is denied: a GCE L4 VM (compute L4 quota = 1).

### D6 — Infrastructure as Code first (Terraform), parameterized by `project_id`
- **Decision:** All GCP resources declared in Terraform; one variable stands the
  whole system up in any account.
- **Why:** Reproducibility = sellability. API enablement is `disable_on_destroy=false`
  so tearing down VRA never breaks other workloads in a shared project.
- **Trade-off:** Writing IaC before the system fully settles risks minor rework.
- **Rejected:** Click-ops in the console (not reproducible), per-account manual setup.

### D7 — Rule storage: flat numpy cosine index, not a managed vector DB
- **Decision:** Store rule embeddings as `vectors.npz` + `meta.json`; brute-force
  cosine search in memory.
- **Why:** The rulebook is ~42 chunks. For that size, brute force is instant,
  free, zero-infra. A managed Vector Search service would be absurd over-engineering.
- **Trade-off:** Wouldn't scale to millions of vectors (we don't have them).
- **Rejected:** Vertex Vector Search / Pinecone (built for scale we don't have).

### D8 — Rule grounding direction: context-stuffing over RAG (for the core rulebook)
- **Decision (direction):** The whole ruleset is only ~20k tokens — small enough to
  put directly in Gemini's context (with context caching) rather than retrieve. RAG
  is reserved for the *growing case-study corpus*, where it actually earns its keep.
- **Why:** Fewer moving parts, no retrieval misses, and it drops a deprecated
  embedding SDK. "Best part is no part."
- **Trade-off:** ~20k input tokens/call (cheap when cached) vs RAG's ~2k.
- **For thread completion:** the built RAG index degrades gracefully (no index in
  the cloud image → reasoning proceeds without citations), so we DON'T refactor
  rule-grounding mid-thread — ship the thread, then wire context-stuffing. *(Lesson:
  don't rebuild a working part while you're closing a tracer bullet.)*
- **Rejected:** Vector RAG as the permanent rulebook mechanism; the deprecated
  `vertexai.language_models` embedding path.

### D9 — Disable Gemini 2.5 "thinking" for the JSON verdict  ❌ SUPERSEDED by D12
- **Decision:** `thinking_budget = 0` on reasoning calls.
- **Why:** 2.5's hidden "thinking" tokens are drawn from the *same* output-token
  budget as the answer and are generated first — they were truncating our JSON.
- **Trade-off:** Less deep reasoning on hard calls (re-enable with a bigger output
  cap if a foul needs it).
- **Rejected:** Just raising max_output_tokens (wasteful; thinking still hidden).

### D10 — Confidence must track *perceptual* certainty (not just rule logic)
- **Decision:** When the relevant region is too small/occluded to resolve (e.g.
  finger grips), the reasoner must output low confidence and **escalate to a human**,
  never confidently auto-clear.
- **Why:** Empirically, the model confidently (0.9) cleared a real small-joint foul
  it physically couldn't see. A confident wrong "no" is the dangerous failure mode.
- **Trade-off:** More calls routed to humans; needs a calibration mechanism.
- **Consequence:** Foul *tiers* — gross-geometry (reaping, out-of-bounds) =
  auto-detect; finger/small-joint = flag-for-human-review.

### D11 — HITL drafts shared via GCS, not in-process memory
- **Decision:** The pipeline (a separate Job process) writes drafts to GCS; the
  HITL console reads pending drafts from GCS.
- **Why:** The Job and the console are different processes/containers — they can't
  share an in-memory queue. GCS is durable, already provisioned, survives restarts.
- **Trade-off:** Eventual-consistency latency (seconds) vs instant in-memory.
- **Rejected:** A shared Pub/Sub "drafts" topic (more infra), Firestore/Redis
  (more infra than a 1-mat v1 needs).

### D12 — Reasoning model: Gemini 2.5 **Pro** with thinking ON (supersedes D9)
- **Decision:** Use `gemini-2.5-pro` with **dynamic thinking** (`thinking_budget = -1`)
  and a generous `max_output_tokens = 4096`.
- **Why:** Judging a foul is a *geometry* problem — e.g. reaping hinges on whether
  the foot crosses the opponent's body **midline**. Flash-without-thinking
  confidently *cleared* real fouls; Pro + thinking actually reasons the geometry
  out before the verdict. The earlier truncation (D9) was a **token-budget** bug
  (thinking shared a 512 cap), not a reason to kill thinking — so we keep thinking
  and give the output room instead.
- **Trade-off:** Pro is slower and ~10× the per-token cost of Flash; thinking adds
  latency + (hidden) token cost. Acceptable: officiating accuracy >> a few cents.
- **Rejected:** Flash + `thinking_budget=0` (cheap but under-reasons and
  over-confidently clears fouls — the dangerous failure mode, see D10).
- **Supporting fix:** `analyze_image` must NOT pass a small `max_tokens` (it was
  hard-coded to 768) — that would re-truncate Pro's thinking. It now defers to
  `gemini_max_output_tokens`.

### D13 — Falcon GPU bring-up log (the five layers we peeled)
Getting Falcon to actually run in the cloud took five distinct fixes — recorded so
nobody re-treads them:
1. `No module named triton` → CPU torch has no Triton → install **CUDA torch**
   (Falcon's attention is GPU-only; reverses D5's CPU-first install trick).
2. `device=cpu` on a GPU box → config default → set **`VRA_FALCON_DEVICE=cuda`**
   on the Job.
3. `Tensor on device cpu ... expected cuda:0` → Falcon's batch engine calls
   `create_block_mask` with no `device=` (defaults to CPU) → **monkeypatch** to
   inject the model device (their demo uses the *paged* engine, so they never hit it).
4. `Failed to find C compiler` → Triton **JIT-compiles** kernels at runtime, needing
   gcc + Python headers → runtime image switched from `python:3.12-slim` to full
   **`python:3.12`**.
5. *(watching)* — first run that gets past kernel compilation.

**Net infra for Falcon:** Cloud Run **Job**, 1× **L4 GPU**, full-python image
(~7-8 GB), torch CUDA + Triton, scale-to-zero. ~5-10¢ per on-demand run.
