"""Generation quality: is the answer grounded in the context and relevant?"""

import pytest
from deepeval import assert_test

from metrics.registry import build_metrics


@pytest.mark.generation
def test_generation(rag_case, llm_test_case, settings, include_llm):
    test_case = llm_test_case(rag_case)
    metrics = build_metrics("generation", test_case, settings, include_llm)
    if not metrics:
        pytest.skip("No applicable generation metrics for this test case")
    assert_test(test_case, metrics, run_async=False)
