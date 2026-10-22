"""Batch runner: Test Case -> Pipeline -> LLMTestCase -> Metrics -> Results.

One failing pipeline call or metric never stops the run: it is recorded as
ERROR and the next item is evaluated.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from deepeval.test_case import LLMTestCase

from config.settings import SUITES, Settings
from evaluation.data_loader import RAGTestCase
from evaluation.test_case_builder import build_llm_test_case, response_from_recording
from metrics.registry import plan_metrics
from pipeline.base import RAGPipeline, RAGResponse
from utils.logger import get_logger

log = get_logger("evaluator")

PASS, FAIL, SKIPPED, ERROR = "PASS", "FAIL", "SKIPPED", "ERROR"


@dataclass
class MetricResult:
    suite: str
    metric: str
    kind: str
    status: str
    score: float | None = None
    threshold: float | None = None
    reason: str | None = None


@dataclass
class CaseResult:
    case_id: str
    query: str
    tags: list[str]
    expected_output: str | None
    actual_output: str | None = None
    retrieval_context: list[str] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)
    latency_seconds: float | None = None
    error: str | None = None
    metrics: list[MetricResult] = field(default_factory=list)

    @property
    def status(self) -> str:
        statuses = {m.status for m in self.metrics}
        if self.error or ERROR in statuses:
            return ERROR
        if FAIL in statuses:
            return FAIL
        return PASS

    def suite_status(self, suite: str) -> str:
        statuses = {m.status for m in self.metrics if m.suite == suite}
        if self.error or ERROR in statuses:
            return ERROR
        if FAIL in statuses:
            return FAIL
        if statuses == {SKIPPED} or not statuses:
            return SKIPPED
        return PASS

    def to_dict(self) -> dict:
        data = asdict(self)
        data["status"] = self.status
        return data


@dataclass
class RunResult:
    run_id: str
    started_at: str
    pipeline: str
    dataset: str
    judge_model: str | None
    suites: list[str]
    duration_seconds: float = 0.0
    cases: list[CaseResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.status == PASS for c in self.cases)

    def summary(self) -> dict:
        def counts(statuses):
            return {s: statuses.count(s) for s in (PASS, FAIL, ERROR, SKIPPED)}

        total = len(self.cases)
        overall = counts([c.status for c in self.cases])
        per_suite = {}
        for suite in self.suites:
            per_suite[suite] = counts([c.suite_status(suite) for c in self.cases])

        per_metric: dict[str, dict] = {}
        for case in self.cases:
            for m in case.metrics:
                entry = per_metric.setdefault(
                    m.metric,
                    {"suite": m.suite, "kind": m.kind, "threshold": m.threshold, "scores": [],
                     PASS: 0, FAIL: 0, ERROR: 0, SKIPPED: 0},
                )
                entry[m.status] += 1
                if m.score is not None:
                    entry["scores"].append(m.score)
        for entry in per_metric.values():
            scores = entry.pop("scores")
            entry["avg_score"] = round(sum(scores) / len(scores), 3) if scores else None
            evaluated = entry[PASS] + entry[FAIL]
            entry["pass_rate"] = round(entry[PASS] / evaluated, 3) if evaluated else None

        return {
            "total_cases": total,
            "overall": overall,
            "pass_rate": round(overall[PASS] / total, 3) if total else 0.0,
            "per_suite": per_suite,
            "per_metric": per_metric,
        }

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "duration_seconds": round(self.duration_seconds, 2),
            "pipeline": self.pipeline,
            "dataset": self.dataset,
            "judge_model": self.judge_model,
            "suites": self.suites,
            "status": PASS if self.passed else FAIL,
            "summary": self.summary(),
            "cases": [c.to_dict() for c in self.cases],
        }


class RAGEvaluator:
    def __init__(
        self,
        settings: Settings,
        pipeline: RAGPipeline,
        suites: list[str] | None = None,
        include_llm: bool = True,
    ):
        self.settings = settings
        self.pipeline = pipeline
        self.suites = list(suites or SUITES)
        self.include_llm = include_llm
        unknown = set(self.suites) - set(SUITES)
        if unknown:
            raise ValueError(f"Unknown suite(s): {sorted(unknown)}. Choose from {list(SUITES)}")

    # -- step 1: get the pipeline output --------------------------------------
    def _call_pipeline(self, case: RAGTestCase) -> tuple[RAGResponse, float | None]:
        if getattr(self.pipeline, "uses_recorded_outputs", False):
            return response_from_recording(case), None
        start = time.perf_counter()
        response = self.pipeline.run(case.query)
        latency = time.perf_counter() - start
        if not isinstance(response, RAGResponse):
            raise TypeError(f"Pipeline must return RAGResponse, got {type(response).__name__}")
        return response, latency

    # -- step 2: score it -------------------------------------------------------
    def _run_metrics(self, suite: str, test_case: LLMTestCase) -> list[MetricResult]:
        planned, skipped = plan_metrics(suite, test_case, self.settings, self.include_llm)
        results = [
            MetricResult(suite, s.key, s.kind, SKIPPED, reason=s.reason,
                         threshold=self.settings.metric_config(suite, s.key).get("threshold"))
            for s in skipped
        ]
        for spec, cfg in planned:
            threshold = float(cfg.get("threshold", 0.5))
            try:
                metric = spec.factory(self.settings, cfg)
                metric.measure(test_case)
                status = PASS if metric.is_successful() else FAIL
                results.append(
                    MetricResult(suite, spec.key, spec.kind, status,
                                 round(metric.score, 3), threshold, metric.reason)
                )
                log.debug("  %-22s %-5s score=%.3f", spec.key, status, metric.score)
            except Exception as exc:  # keep going: one bad metric must not kill the run
                log.error("  %s/%s errored: %s", suite, spec.key, exc)
                results.append(
                    MetricResult(suite, spec.key, spec.kind, ERROR, threshold=threshold,
                                 reason=f"{type(exc).__name__}: {exc}")
                )
        return results

    def evaluate_case(self, case: RAGTestCase) -> CaseResult:
        result = CaseResult(case.id, case.query, case.tags, case.expected_output)
        try:
            response, latency = self._call_pipeline(case)
        except Exception as exc:
            log.error("[%s] pipeline failed: %s", case.id, exc)
            result.error = f"Pipeline error - {type(exc).__name__}: {exc}"
            return result

        result.actual_output = response.answer
        result.retrieval_context = list(response.retrieved_contexts)
        result.source_ids = list(response.source_ids)
        result.latency_seconds = round(latency, 3) if latency is not None else None

        test_case = build_llm_test_case(case, response, latency)
        for suite in self.suites:
            result.metrics.extend(self._run_metrics(suite, test_case))
        return result

    def run(self, cases: list[RAGTestCase], dataset_name: str = "") -> RunResult:
        started = datetime.now(timezone.utc)
        run = RunResult(
            run_id=started.strftime("%Y%m%d_%H%M%S"),
            started_at=started.isoformat(timespec="seconds"),
            pipeline=getattr(self.pipeline, "name", type(self.pipeline).__name__),
            dataset=dataset_name,
            judge_model=self.settings.eval_model if self.include_llm else None,
            suites=self.suites,
        )
        log.info("Evaluating %d case(s) | suites=%s | llm_metrics=%s",
                 len(cases), ",".join(self.suites), "on" if self.include_llm else "off")
        t0 = time.perf_counter()
        for i, case in enumerate(cases, start=1):
            case_result = self.evaluate_case(case)
            run.cases.append(case_result)
            log.info("[%d/%d] %-8s %s", i, len(cases), case.id, case_result.status)
        run.duration_seconds = time.perf_counter() - t0
        return run
