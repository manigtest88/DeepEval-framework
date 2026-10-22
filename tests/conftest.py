"""Shared pytest fixtures.

RAG evaluation tests (tests/rag) are parametrized with every case in the
dataset (EVAL_DATASET). Pipeline output is computed once per case and reused
by the retrieval, generation and end-to-end tests.
"""

import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

import pytest  # noqa: E402

from config.settings import load_settings  # noqa: E402
from evaluation.data_loader import load_test_cases  # noqa: E402
from evaluation.test_case_builder import build_llm_test_case, response_from_recording  # noqa: E402
from pipeline.base import load_pipeline  # noqa: E402

SETTINGS = load_settings()


def pytest_generate_tests(metafunc):
    if "rag_case" in metafunc.fixturenames:
        cases = load_test_cases(SETTINGS.dataset_path)
        metafunc.parametrize("rag_case", cases, ids=[c.id for c in cases])


@pytest.fixture(scope="session")
def settings():
    return SETTINGS


@pytest.fixture(scope="session")
def include_llm(settings):
    """LLM metrics run only when judge credentials exist and EVAL_NO_LLM is not set."""
    if os.getenv("EVAL_NO_LLM", "").lower() in ("1", "true", "yes"):
        return False
    return settings.has_judge_credentials


@pytest.fixture(scope="session")
def pipeline(settings):
    return load_pipeline(settings.pipeline_path)


@pytest.fixture(scope="session")
def llm_test_case(pipeline):
    """Returns a function: RAGTestCase -> LLMTestCase (cached per case id)."""
    import time

    cache = {}

    def get(case):
        if case.id not in cache:
            if getattr(pipeline, "uses_recorded_outputs", False):
                cache[case.id] = build_llm_test_case(case, response_from_recording(case))
            else:
                start = time.perf_counter()
                response = pipeline.run(case.query)
                cache[case.id] = build_llm_test_case(case, response, time.perf_counter() - start)
        return cache[case.id]

    return get
