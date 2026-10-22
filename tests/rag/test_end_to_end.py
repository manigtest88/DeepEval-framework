"""End-to-end quality: is the final answer correct and fast enough?"""

import pytest
from deepeval import assert_test

from metrics.registry import build_metrics


@pytest.mark.e2e
def test_end_to_end(rag_case, llm_test_case, settings, include_llm):
    test_case = llm_test_case(rag_case)
    metrics = build_metrics("end_to_end", test_case, settings, include_llm)
    if not metrics:
        pytest.skip("No applicable end_to_end metrics for this test case")
    assert_test(test_case, metrics, run_async=False)
