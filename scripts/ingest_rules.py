"""One-shot: build the IBJJF rule index for RAG.

Reads every PDF in data/rules/, chunks + embeds, persists the vector index.
Run: `make ingest-rules`.
"""

from __future__ import annotations

from vra.config import settings
from vra.knowledge.ingest import ingest_dir
from vra.knowledge.store import VectorStore


def main() -> None:
    print(f"📚 Ingesting rulebooks from {settings.rules_dir} …")
    chunks = ingest_dir(settings.rules_dir)
    store = VectorStore()
    store.build(chunks)
    print(f"✅ Indexed {len(chunks)} chunks → {settings.index_dir}")


if __name__ == "__main__":
    main()
