"""Which metrics belong to which suite, and what data each one needs.

To add a metric: write a factory (LLM) or a DeterministicMetric subclass,
add a MetricSpec below, and add a config entry in config/thresholds.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

from config.settings import Settings
from metrics import deterministic as det
from metrics import llm_metrics as llm

LLM = "llm"
DETERMINISTIC = "deterministic"


@dataclass(frozen=True)
class MetricSpec:
    key: str                       # name used in thresholds.yaml
    kind: str                      # LLM or DETERMINISTIC
    factory: Callable[[Settings, dict], BaseMetric]
    requires: tuple[str, ...] = ()  # test-case data the metric needs


def _llm(fn):
    return lambda settings, cfg: fn(settings, float(cfg.get("threshold", 0.5)))


def _det(cls):
    def build(settings, cfg):
        options = {k: v for k, v in cfg.items() if k not in ("enabled", "threshold")}
        return cls(threshold=float(cfg.get("threshold", 1.0)), **options)
    return build


SUITE_METRICS: dict[str, list[MetricSpec]] = {
    "retrieval": [
        MetricSpec("contextual_relevancy", LLM, _llm(llm.contextual_relevancy), ("retrieval_context",)),
        MetricSpec("contextual_precision", LLM, _llm(llm.contextual_precision), ("retrieval_context", "expected_output")),
        MetricSpec("contextual_recall", LLM, _llm(llm.contextual_recall), ("retrieval_context", "expected_output")),
        MetricSpec("context_retrieved", DETERMINISTIC, _det(det.ContextRetrievedMetric)),
        MetricSpec("source_hit_rate", DETERMINISTIC, _det(det.SourceHitRateMetric), ("expected_sources",)),
    ],
    "generation": [
        MetricSpec("faithfulness", LLM, _llm(llm.faithfulness), ("retrieval_context",)),
        MetricSpec("answer_relevancy", LLM, _llm(llm.answer_relevancy)),
        MetricSpec("answer_not_empty", DETERMINISTIC, _det(det.AnswerNotEmptyMetric)),
        MetricSpec("keyword_coverage", DETERMINISTIC, _det(det.KeywordCoverageMetric), ("required_keywords",)),
        MetricSpec("answer_length", DETERMINISTIC, _det(det.AnswerLengthMetric)),
    ],
    "end_to_end": [
        MetricSpec("answer_correctness", LLM, _llm(llm.answer_correctness), ("expected_output",)),
        MetricSpec("latency", DETERMINISTIC, _det(det.LatencyMetric), ("latency_seconds",)),
    ],
}


def _has(test_case: LLMTestCase, field: str) -> bool:
    if field in ("retrieval_context", "expected_output"):
        return bool(getattr(test_case, field))
    value = (test_case.metadata or {}).get(field)
    return value is not None and value != []


@dataclass
class SkippedMetric:
    key: str
    kind: str
    reason: str


def plan_metrics(
    suite: str, test_case: LLMTestCase, settings: Settings, include_llm: bool = True
) -> tuple[list[tuple[MetricSpec, dict]], list[SkippedMetric]]:
    """Decide which metrics to run for one test case.

    Returns (specs_to_run_with_config, skipped). A metric is skipped when it is
    disabled, when LLM metrics are turned off, or when the test case lacks data
    it needs (e.g. no expected_output for Contextual Recall).
    """
    if suite not in SUITE_METRICS:
        raise ValueError(f"Unknown suite {suite!r}. Choose from {list(SUITE_METRICS)}")

    to_run, skipped = [], []
    for spec in SUITE_METRICS[suite]:
        cfg = settings.metric_config(suite, spec.key)
        if not cfg.get("enabled", False):
            skipped.append(SkippedMetric(spec.key, spec.kind, "disabled in config"))
        elif spec.kind == LLM and not include_llm:
            skipped.append(SkippedMetric(spec.key, spec.kind, "LLM metrics turned off"))
        elif missing := [f for f in spec.requires if not _has(test_case, f)]:
            skipped.append(SkippedMetric(spec.key, spec.kind, f"test case has no {', '.join(missing)}"))
        else:
            to_run.append((spec, cfg))
    return to_run, skipped


def build_metrics(
    suite: str, test_case: LLMTestCase, settings: Settings, include_llm: bool = True
) -> list[BaseMetric]:
    """Fresh metric instances for one test case (used by the pytest tests)."""
    planned, _ = plan_metrics(suite, test_case, settings, include_llm)
    return [spec.factory(settings, cfg) for spec, cfg in planned]
