"""Turn the rulebook PDFs into retrievable, embedded chunks.

KISS: paragraph-ish chunking with a light overlap, plus a best-effort rule-id
parse (e.g. "6.2") so citations can name the rule. Embeddings are pluggable —
local sentence-transformers or Vertex — selected by config.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from vra.config import EmbeddingBackend, settings

_RULE_ID = re.compile(r"\b(\d+\.\d+(?:\.\d+)?)\b")


@dataclass
class Chunk:
    text: str
    source: str
    rule_id: str = ""
    title: str = ""
    embedding: list[float] = field(default_factory=list)


def extract_text(pdf_path: Path) -> str:
    """Extract raw text from a PDF (pypdf — base dep, no system libs)."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, source: str, target_chars: int = 900, overlap: int = 150) -> list[Chunk]:
    """Split on blank lines, then pack paragraphs into ~target_chars windows."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[Chunk] = []
    buf = ""
    for para in paras:
        if buf and len(buf) + len(para) > target_chars:
            chunks.append(_make_chunk(buf, source))
            buf = buf[-overlap:] + " " + para
        else:
            buf = f"{buf}\n{para}".strip()
    if buf:
        chunks.append(_make_chunk(buf, source))
    return chunks


def _make_chunk(text: str, source: str) -> Chunk:
    m = _RULE_ID.search(text)
    rule_id = m.group(1) if m else ""
    title = text.split("\n", 1)[0][:80]
    return Chunk(text=text, source=source, rule_id=rule_id, title=title)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch using the configured backend. Lazy imports."""
    if settings.embedding_backend is EmbeddingBackend.VERTEX:
        from vertexai.language_models import TextEmbeddingModel

        model = TextEmbeddingModel.from_pretrained(settings.vertex_embedding_model)
        # Vertex caps each request at 250 instances AND ~20k tokens, so batch small.
        out: list[list[float]] = []
        batch = 8
        for i in range(0, len(texts), batch):
            out.extend(e.values for e in model.get_embeddings(texts[i : i + batch]))
        return out
    # local default
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(settings.local_embedding_model)
    return model.encode(texts, normalize_embeddings=True).tolist()


def ingest_dir(rules_dir: Path | None = None) -> list[Chunk]:
    """Read every PDF in ``rules_dir`` and return embedded chunks."""
    rules_dir = rules_dir or settings.rules_dir
    pdfs = sorted(rules_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {rules_dir}")
    chunks: list[Chunk] = []
    for pdf in pdfs:
        chunks.extend(chunk_text(extract_text(pdf), source=pdf.name))
    embeddings = embed_texts([c.text for c in chunks])
    for c, e in zip(chunks, embeddings, strict=True):
        c.embedding = e
    return chunks
