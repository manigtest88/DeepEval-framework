"""Retrieval quality: is the right context fetched?"""

import pytest
from deepeval import assert_test

from metrics.registry import build_metrics


@pytest.mark.retrieval
def test_retrieval(rag_case, llm_test_case, settings, include_llm):
    test_case = llm_test_case(rag_case)
    metrics = build_metrics("retrieval", test_case, settings, include_llm)
    if not metrics:
        pytest.skip("No applicable retrieval metrics for this test case")
    assert_test(test_case, metrics, run_async=False)
