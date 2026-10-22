"""Deterministic (rule-based) checks implemented as DeepEval custom metrics.

They follow DeepEval's BaseMetric contract, so they run side by side with the
LLM-based metrics, show up in the same reports, and work with `assert_test`.
They are free, fast and repeatable - good as a first gate in CI.

Extra data needed by these checks travels in `LLMTestCase.metadata`:
    expected_sources, source_ids, required_keywords, latency_seconds
"""

from __future__ import annotations

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


class DeterministicMetric(BaseMetric):
    """Base class: subclasses implement `_evaluate` -> (score, reason)."""

    metric_name = "Deterministic Metric"

    def __init__(self, threshold: float = 1.0, **options):
        self.threshold = threshold
        self.options = options
        self.include_reason = True
        self.async_mode = False
        self.strict_mode = False
        self.evaluation_model = "deterministic"
        self.evaluation_cost = 0.0

    def _evaluate(self, test_case: LLMTestCase) -> tuple[float, str]:
        raise NotImplementedError

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        try:
            self.score, self.reason = self._evaluate(test_case)
        except Exception as exc:
            self.error = str(exc)
            raise
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.error is not None or self.score is None:
            self.success = False
        else:
            self.success = self.score >= self.threshold
        return self.success

    @property
    def __name__(self) -> str:
        return self.metric_name


def _meta(test_case: LLMTestCase, key: str, default=None):
    return (test_case.metadata or {}).get(key, default)


# --------------------------------------------------------------------------- #
# Retrieval checks
# --------------------------------------------------------------------------- #
class ContextRetrievedMetric(DeterministicMetric):
    """PASS if the retriever returned at least one non-empty chunk."""

    metric_name = "Context Retrieved"

    def _evaluate(self, test_case):
        chunks = [c for c in (test_case.retrieval_context or []) if str(c).strip()]
        if chunks:
            return 1.0, f"{len(chunks)} chunk(s) retrieved."
        return 0.0, "No context was retrieved."


class SourceHitRateMetric(DeterministicMetric):
    """Fraction of expected source documents that were actually retrieved."""

    metric_name = "Source Hit Rate"

    def _evaluate(self, test_case):
        expected = set(_meta(test_case, "expected_sources", []))
        retrieved = set(_meta(test_case, "source_ids", []))
        hits = expected & retrieved
        score = len(hits) / len(expected)
        missing = sorted(expected - retrieved)
        reason = f"Retrieved {len(hits)}/{len(expected)} expected source(s)."
        if missing:
            reason += f" Missing: {missing}. Got: {sorted(retrieved)}."
        return score, reason


# --------------------------------------------------------------------------- #
# Generation checks
# --------------------------------------------------------------------------- #
class AnswerNotEmptyMetric(DeterministicMetric):
    metric_name = "Answer Not Empty"

    def _evaluate(self, test_case):
        if (test_case.actual_output or "").strip():
            return 1.0, "Answer is non-empty."
        return 0.0, "Answer is empty."


class KeywordCoverageMetric(DeterministicMetric):
    """Fraction of required keywords present in the answer (case-insensitive)."""

    metric_name = "Keyword Coverage"

    def _evaluate(self, test_case):
        keywords = _meta(test_case, "required_keywords", [])
        answer = (test_case.actual_output or "").lower()
        found = [k for k in keywords if k.lower() in answer]
        missing = [k for k in keywords if k not in found]
        reason = f"Found {len(found)}/{len(keywords)} keyword(s)."
        if missing:
            reason += f" Missing: {missing}."
        return len(found) / len(keywords), reason


class AnswerLengthMetric(DeterministicMetric):
    """PASS if the answer is at most `max_chars` characters."""

    metric_name = "Answer Length"

    def _evaluate(self, test_case):
        max_chars = int(self.options.get("max_chars", 1500))
        length = len(test_case.actual_output or "")
        if length <= max_chars:
            return 1.0, f"Answer length {length} <= {max_chars} chars."
        return 0.0, f"Answer length {length} exceeds {max_chars} chars."


# --------------------------------------------------------------------------- #
# End-to-end checks
# --------------------------------------------------------------------------- #
class LatencyMetric(DeterministicMetric):
    """PASS if the pipeline answered within `max_seconds`."""

    metric_name = "Latency"

    def _evaluate(self, test_case):
        max_seconds = float(self.options.get("max_seconds", 10))
        latency = float(_meta(test_case, "latency_seconds"))
        if latency <= max_seconds:
            return 1.0, f"Latency {latency:.3f}s <= {max_seconds}s."
        return 0.0, f"Latency {latency:.3f}s exceeds {max_seconds}s."
