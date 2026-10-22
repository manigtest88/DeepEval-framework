"""TEMPLATE: copy this file to connect your real RAG pipeline.

1. Copy to e.g. pipeline/my_pipeline.py
2. Fill in `run()` by calling your existing code (function, class or HTTP API).
3. Set RAG_PIPELINE=pipeline.my_pipeline:MyRAGPipeline in .env
   (or pass --pipeline on the command line).

Your pipeline code itself does not change - this adapter only translates its
output into a RAGResponse.
"""

from __future__ import annotations

import os

from pipeline.base import RAGPipeline, RAGResponse


class MyRAGPipeline(RAGPipeline):
    name = "my-rag-pipeline"

    def __init__(self) -> None:
        # Example: read endpoints/keys from the environment, never hardcode them.
        self.endpoint = os.getenv("MY_RAG_ENDPOINT", "http://localhost:8000/ask")

    def run(self, query: str) -> RAGResponse:
        # --- Option A: in-process Python pipeline ----------------------------
        # from my_app.rag import answer_question
        # result = answer_question(query)
        # return RAGResponse(
        #     answer=result["answer"],
        #     retrieved_contexts=[doc.page_content for doc in result["docs"]],
        #     source_ids=[doc.metadata["id"] for doc in result["docs"]],
        # )

        # --- Option B: pipeline exposed over HTTP ----------------------------
        # import requests
        # resp = requests.post(self.endpoint, json={"query": query}, timeout=60)
        # resp.raise_for_status()
        # body = resp.json()
        # return RAGResponse(
        #     answer=body["answer"],
        #     retrieved_contexts=[c["text"] for c in body["contexts"]],
        #     source_ids=[c["id"] for c in body["contexts"]],
        # )
        raise NotImplementedError("Implement MyRAGPipeline.run() to call your pipeline.")
