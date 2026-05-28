"""Query the rule index → ``RuleCitation`` objects for the reasoning layer."""

from __future__ import annotations

from vra.knowledge.ingest import embed_texts
from vra.knowledge.store import VectorStore
from vra.report.schema import RuleCitation


class RuleRetriever:
    def __init__(self, store: VectorStore | None = None) -> None:
        self.store = store or VectorStore()

    def retrieve(self, query: str, k: int = 3) -> list[RuleCitation]:
        embedding = embed_texts([query])[0]
        hits = self.store.search(embedding, k=k)
        return [
            RuleCitation(
                rule_id=meta.get("rule_id") or "n/a",
                title=meta.get("title", ""),
                text=meta.get("text", ""),
                source=meta.get("source", ""),
                score=max(0.0, min(1.0, score)),
            )
            for meta, score in hits
        ]
