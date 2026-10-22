"""Turn (test case + pipeline output) into a DeepEval LLMTestCase."""

from __future__ import annotations

from deepeval.test_case import LLMTestCase

from evaluation.data_loader import RAGTestCase
from pipeline.base import RAGResponse


def build_llm_test_case(
    case: RAGTestCase, response: RAGResponse, latency_seconds: float | None = None
) -> LLMTestCase:
    return LLMTestCase(
        name=case.id,
        input=case.query,
        actual_output=response.answer,
        expected_output=case.expected_output,
        retrieval_context=list(response.retrieved_contexts),
        completion_time=latency_seconds,
        tags=case.tags or None,
        metadata={
            "test_case_id": case.id,
            "expected_sources": case.expected_sources,
            "source_ids": list(response.source_ids),
            "required_keywords": case.required_keywords,
            "latency_seconds": latency_seconds,
            "pipeline_metadata": response.metadata,
        },
    )


def response_from_recording(case: RAGTestCase) -> RAGResponse:
    """Build a RAGResponse from outputs stored in the dataset (RecordedPipeline)."""
    if case.actual_output is None:
        raise ValueError(f"{case.id}: recorded mode needs 'actual_output' in the dataset")
    return RAGResponse(
        answer=case.actual_output,
        retrieved_contexts=case.retrieval_context,
        source_ids=case.source_ids,
        metadata={"recorded": True},
    )
