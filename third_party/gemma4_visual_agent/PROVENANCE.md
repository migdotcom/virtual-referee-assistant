# Vendored: Gemma4-Visual-Agent

- **Source:** https://github.com/migdotcom/Gemma4-Visual-Agent
  (a fork of https://github.com/PromtEngineer/Gemma4-Visual-Agent)
- **Pinned commit:** see `.upstream_commit` (`a57f4faa75ba7bdd88608df487d8d62359be2c22`)
- **Vendored:** 2026-05-28

## What's here and why

| File | Purpose |
|---|---|
| `agent.py` | Reference implementation of the Falcon `tool_detect` + Gemma `tool_vlm` calls and the agentic loop. **Read-only reference.** |
| `video_tracker.py` | Reference IoU `SimpleTracker` for cross-frame identity. |
| `UPSTREAM_ARCHITECTURE.md` | Upstream's own architecture notes. |

## How we use it

We do **not** import these modules — `agent.py` imports Gradio and instantiates
`gr.Progress()` at module load. Instead, `vra/perception/mlx_client.py` and
`vra/reasoning/mlx_client.py` **re-implement the minimal Falcon/Gemma calls**
(faithful to the call sites here) behind our own `PerceptionClient` / `ReasoningClient`
interfaces. This keeps our package import-light and dependency-clean ("best part is
no part").

## ⚠️ License

The upstream repo ships **no LICENSE file**. Before any commercial distribution we
must clarify licensing with the upstream author(s) — absent a license, default
copyright applies. Our adaptation lives in `vra/` (our own code); this folder is the
reference of record. **Action item: confirm license before selling.**
