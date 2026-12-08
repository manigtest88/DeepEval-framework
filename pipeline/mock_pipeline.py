"""A tiny, deterministic RAG pipeline used for demos and framework self-tests.

Retrieval: keyword-overlap scoring over data/knowledge_base.json.
Generation: extractive - returns the most relevant sentences from the top chunk.
No LLM, no network, so the framework can be exercised for free.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pipeline.base import RAGPipeline, RAGResponse

_DEFAULT_KB = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"
_STOPWORDS = {
    "a", "an", "the", "is", "are", "do", "does", "i", "my", "can", "how", "what",
    "of", "to", "for", "in", "on", "and", "or", "you", "your", "it", "be", "with",
}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS}


class MockRAGPipeline(RAGPipeline):
    name = "mock-keyword-rag"

    def __init__(self, knowledge_base: str | Path = _DEFAULT_KB, top_k: int = 2):
        with Path(knowledge_base).open(encoding="utf-8") as f:
            self.documents: list[dict] = json.load(f)
        self.top_k = top_k

    def _retrieve(self, query: str) -> list[dict]:
        q = _tokens(query)
        scored = [(len(q & _tokens(d["title"] + " " + d["content"])), d) for d in self.documents]
        scored = [s for s in scored if s[0] > 0]
        scored.sort(key=lambda s: s[0], reverse=True)
        return [d for _, d in scored[: self.top_k]]

    def _generate(self, query: str, docs: list[dict]) -> str:
        if not docs:
            return "I'm sorry, I could not find information about that."
        q = _tokens(query)
        sentences = re.split(r"(?<=[.!?])\s+", docs[0]["content"])
        ranked = sorted(sentences, key=lambda s: len(q & _tokens(s)), reverse=True)
        top_sentences = [s for s in ranked if len(q & _tokens(s)) > 0]
        if not top_sentences:
            top_sentences = ranked[:3]
        return " ".join(top_sentences[:3])

    def run(self, query: str) -> RAGResponse:
        docs = self._retrieve(query)
        return RAGResponse(
            answer=self._generate(query, docs),
            retrieved_contexts=[d["content"] for d in docs],
            source_ids=[d["id"] for d in docs],
            metadata={"pipeline": self.name, "top_k": self.top_k},
        )
