"""Local vector store — a numpy cosine index persisted to disk.

KISS / "no part": the rulebook is small (a few hundred chunks), so a managed
Vector Search service is overkill. A single ``.npz`` (matrix) + ``.json``
(metadata) gives us instant, dependency-free, reproducible retrieval. The
interface is small enough to swap for Vertex Vector Search later if scale ever
demands it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vra.config import settings
from vra.knowledge.ingest import Chunk


class VectorStore:
    def __init__(self, index_dir: Path | None = None) -> None:
        self.index_dir = index_dir or settings.index_dir
        self._matrix: np.ndarray | None = None
        self._meta: list[dict] = []

    @property
    def _vec_path(self) -> Path:
        return self.index_dir / "vectors.npz"

    @property
    def _meta_path(self) -> Path:
        return self.index_dir / "meta.json"

    def build(self, chunks: list[Chunk]) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        matrix = np.array([c.embedding for c in chunks], dtype=np.float32)
        np.savez_compressed(self._vec_path, matrix=matrix)
        self._meta = [
            {"text": c.text, "source": c.source, "rule_id": c.rule_id, "title": c.title}
            for c in chunks
        ]
        self._meta_path.write_text(json.dumps(self._meta, ensure_ascii=False))
        self._matrix = matrix

    def load(self) -> None:
        if not self._vec_path.exists():
            raise FileNotFoundError(f"No index at {self.index_dir}. Run `make ingest-rules` first.")
        self._matrix = np.load(self._vec_path)["matrix"]
        self._meta = json.loads(self._meta_path.read_text())

    def search(self, query_embedding: list[float], k: int = 3) -> list[tuple[dict, float]]:
        if self._matrix is None:
            self.load()
        q = np.array(query_embedding, dtype=np.float32)
        # Cosine similarity (embeddings may not be pre-normalized).
        qn = q / (np.linalg.norm(q) + 1e-9)
        mn = self._matrix / (np.linalg.norm(self._matrix, axis=1, keepdims=True) + 1e-9)
        scores = mn @ qn
        top = np.argsort(-scores)[:k]
        return [(self._meta[i], float(scores[i])) for i in top]
