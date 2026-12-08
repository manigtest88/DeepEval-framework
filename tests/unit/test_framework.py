"""Unit tests for the framework itself. No LLM / API key required."""

import json

import pytest
from deepeval.test_case import LLMTestCase

from config.settings import load_settings
from evaluation.data_loader import DatasetError, load_test_cases
from evaluation.evaluator import ERROR, FAIL, PASS, SKIPPED, RAGEvaluator
from evaluation.reporter import render_markdown, write_reports
from metrics.deterministic import (
    ContextRetrievedMetric,
    KeywordCoverageMetric,
    LatencyMetric,
    SourceHitRateMetric,
)
from metrics.registry import plan_metrics
from pipeline.base import RAGPipeline, RAGResponse, load_pipeline
from pipeline.mock_pipeline import MockRAGPipeline


# --------------------------------------------------------------------------- #
# Test doubles
# --------------------------------------------------------------------------- #
class FixedPipeline(RAGPipeline):
    name = "fixed"

    def __init__(self, answer="Pro includes 1 TB of storage.", contexts=("Pro includes 1 TB.",),
                 sources=("doc_storage_limits",)):
        self.answer, self.contexts, self.sources = answer, list(contexts), list(sources)

    def run(self, query):
        return RAGResponse(self.answer, self.contexts, self.sources)


class BrokenPipeline(RAGPipeline):
    def run(self, query):
        raise ConnectionError("vector store unreachable")


def _tc(**kw):
    defaults = dict(input="q", actual_output="answer", retrieval_context=["ctx"], metadata={})
    defaults.update(kw)
    return LLMTestCase(**defaults)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def test_loads_sample_json_and_csv():
    assert len(load_test_cases("data/rag_test_cases.json")) == 7
    csv_cases = load_test_cases("data/rag_test_cases.csv")
    assert csv_cases[1].required_keywords == ["authenticator", "hardware"]  # '|' separated
    assert csv_cases[0].tags == ["plans", "smoke"]


def test_tag_filter():
    cases = load_test_cases("data/rag_test_cases.json", tags=["smoke"])
    assert {c.id for c in cases} == {"TC001", "TC002"}


@pytest.mark.parametrize("content, message", [
    ('{"not": "a list"}', "must be a list"),
    ('[{"id": "X"}]', "missing a 'query'"),
    ('[{"id": "A", "query": "q"}, {"id": "A", "query": "q2"}]', "duplicate"),
    ("{broken", "invalid JSON"),
])
def test_invalid_datasets_raise(tmp_path, content, message):
    path = tmp_path / "bad.json"
    path.write_text(content)
    with pytest.raises(DatasetError, match=message):
        load_test_cases(path)


def test_missing_dataset_raises():
    with pytest.raises(DatasetError, match="not found"):
        load_test_cases("data/does_not_exist.json")


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
def test_invalid_threshold_rejected(tmp_path):
    cfg = tmp_path / "t.yaml"
    cfg.write_text("suites:\n  generation:\n    faithfulness: {enabled: true, threshold: 1.5}\n")
    with pytest.raises(ValueError, match="threshold"):
        load_settings(str(cfg))


# --------------------------------------------------------------------------- #
# Deterministic metrics
# --------------------------------------------------------------------------- #
def test_context_retrieved():
    assert ContextRetrievedMetric().measure(_tc()) == 1.0
    assert ContextRetrievedMetric().measure(_tc(retrieval_context=[])) == 0.0


def test_source_hit_rate_partial():
    m = SourceHitRateMetric(threshold=1.0)
    m.measure(_tc(metadata={"expected_sources": ["a", "b"], "source_ids": ["a", "c"]}))
    assert m.score == 0.5 and not m.is_successful() and "Missing: ['b']" in m.reason


def test_source_hit_rate_extracted_filenames():
    m = SourceHitRateMetric(threshold=1.0)
    # Expected filename only vs full retrieved paths with directories and unrelated files
    m.measure(
        _tc(
            metadata={
                "expected_sources": ["ISOFAQ.pdf"],
                "source_ids": [
                    "Ask-Me/News And Alerts/ISOFAQ.pdf",
                    "Ask-Me/Operations FAQ’s/ISOFAQ.pdf",
                    "Ask-Me/Operations and Annual Inventory/Operations Tasks/Liquidation/Liquidation Reference Guide.pdf",
                    "Ask-Me/Operations and Annual Inventory/Store Systems/Aged_Liquidation.pdf",
                ],
            }
        )
    )
    assert m.score == 1.0 and m.is_successful()
    assert "Found matching documents: ['ISOFAQ.pdf']" in m.reason


def test_source_hit_rate_windows_slashes_and_case():
    m = SourceHitRateMetric(threshold=1.0)
    m.measure(
        _tc(
            metadata={
                "expected_sources": ["CPRGoBackAide.pdf"],
                "source_ids": [r"Ask-Me\Customer Service\cprgobackaide.pdf"],
            }
        )
    )
    assert m.score == 1.0 and m.is_successful()


def test_keyword_coverage_is_case_insensitive():
    m = KeywordCoverageMetric(threshold=0.5)
    m.measure(_tc(actual_output="Refunds within 30 DAYS", metadata={"required_keywords": ["30 days", "annual"]}))
    assert m.score == 0.5 and m.is_successful()


def test_latency_threshold():
    m = LatencyMetric(max_seconds=1)
    m.measure(_tc(metadata={"latency_seconds": 2.5}))
    assert not m.is_successful()


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def test_metrics_skipped_when_data_missing():
    settings = load_settings()
    planned, skipped = plan_metrics("retrieval", _tc(), settings, include_llm=True)
    skipped_keys = {s.key for s in skipped}
    # No expected_output / expected_sources on this test case
    assert {"contextual_precision", "contextual_recall", "source_hit_rate"} <= skipped_keys
    assert {spec.key for spec, _ in planned} == {"contextual_relevancy", "context_retrieved"}


def test_llm_metrics_skipped_with_no_llm():
    planned, _ = plan_metrics("generation", _tc(), load_settings(), include_llm=False)
    assert all(spec.kind == "deterministic" for spec, _ in planned)


# --------------------------------------------------------------------------- #
# Pipelines
# --------------------------------------------------------------------------- #
def test_mock_pipeline_retrieves_expected_doc():
    response = MockRAGPipeline().run("How much storage does the Pro plan include?")
    assert response.source_ids[0] == "doc_storage_limits"
    assert "1 TB" in response.answer


def test_load_pipeline_validation():
    assert isinstance(load_pipeline("pipeline.mock_pipeline:MockRAGPipeline"), MockRAGPipeline)
    with pytest.raises(ValueError):
        load_pipeline("no_colon_here")
    with pytest.raises(TypeError):
        load_pipeline("evaluation.data_loader:RAGTestCase")


# --------------------------------------------------------------------------- #
# Evaluator + reporting
# --------------------------------------------------------------------------- #
def _run(pipeline, tmp_path, cases_json):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(cases_json))
    evaluator = RAGEvaluator(load_settings(), pipeline, include_llm=False)
    return evaluator.run(load_test_cases(path), dataset_name="cases.json")


CASE = [{"id": "T1", "query": "Pro storage?", "expected_sources": ["doc_storage_limits"],
         "required_keywords": ["1 TB"]}]


def test_evaluator_pass(tmp_path):
    run = _run(FixedPipeline(), tmp_path, CASE)
    assert run.passed and run.cases[0].status == PASS
    statuses = {m.metric: m.status for m in run.cases[0].metrics}
    assert statuses["source_hit_rate"] == PASS and statuses["faithfulness"] == SKIPPED


def test_evaluator_fail(tmp_path):
    run = _run(FixedPipeline(answer="I don't know.", sources=["other"]), tmp_path, CASE)
    case = run.cases[0]
    assert case.status == FAIL and case.suite_status("retrieval") == FAIL
    assert not run.passed


def test_pipeline_error_is_recorded_not_raised(tmp_path):
    run = _run(BrokenPipeline(), tmp_path, CASE + [{"id": "T2", "query": "another"}])
    assert [c.status for c in run.cases] == [ERROR, ERROR]
    assert "vector store unreachable" in run.cases[0].error


def test_reports_written(tmp_path):
    run = _run(FixedPipeline(answer="nope", sources=["other"]), tmp_path, CASE)
    paths = write_reports(run, tmp_path / "reports")
    data = json.loads(paths["json"].read_text())
    assert data["status"] == FAIL and data["summary"]["total_cases"] == 1
    assert "keyword_coverage" in paths["csv"].read_text()
    assert "## Failed / errored cases" in render_markdown(run)
