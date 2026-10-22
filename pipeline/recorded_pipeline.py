"""Evaluate pre-recorded outputs without calling any pipeline.

Use this when your RAG system can't be called from Python (other language,
production logs, a QA export). Add `actual_output` and `retrieval_context`
to each test case in the dataset and run with:

    python run_evaluation.py --pipeline pipeline.recorded_pipeline:RecordedPipeline
"""

from __future__ import annotations

from pipeline.base import RAGPipeline, RAGResponse


class RecordedPipeline(RAGPipeline):
    name = "recorded-outputs"
    # The runner checks this flag and builds the response from the test case itself.
    uses_recorded_outputs = True

    def run(self, query: str) -> RAGResponse:  # pragma: no cover - never called directly
        raise RuntimeError("RecordedPipeline reads outputs from the dataset; run() is not used.")
