"""Write evaluation results as JSON (full detail), CSV (one row per metric)
and Markdown (human-readable summary, renders nicely in CI job summaries)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from evaluation.evaluator import FAIL, ERROR, RunResult
from utils.logger import get_logger

log = get_logger("reporter")


def _fmt(value) -> str:
    return "-" if value is None else (f"{value:.2f}" if isinstance(value, float) else str(value))


def write_json(run: RunResult, path: Path) -> Path:
    path.write_text(json.dumps(run.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_csv(run: RunResult, path: Path) -> Path:
    columns = [
        "run_id",
        "case_id",
        "case_status",
        "query",
        "expected_output",
        "actual_output",
        "suite",
        "metric",
        "kind",
        "status",
        "score",
        "threshold",
        "passed",
        "reason",
        "error",
        "latency_seconds",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for case in run.cases:
            base = {
                "run_id": run.run_id,
                "case_id": case.case_id,
                "case_status": case.status,
                "query": case.query,
                "expected_output": case.expected_output or "",
                "actual_output": case.actual_output or "",
                "error": case.error or "",
                "latency_seconds": case.latency_seconds,
            }
            if case.error and not case.metrics:
                writer.writerow({
                    **base,
                    "suite": "pipeline",
                    "metric": "invocation",
                    "kind": "error",
                    "status": ERROR,
                    "score": 0.0,
                    "threshold": 1.0,
                    "passed": False,
                    "reason": case.error,
                })
            for m in case.metrics:
                writer.writerow({
                    **base,
                    "suite": m.suite,
                    "metric": m.metric,
                    "kind": m.kind,
                    "status": m.status,
                    "score": m.score,
                    "threshold": m.threshold,
                    "passed": m.status == "PASS",
                    "reason": m.reason,
                })
    return path


def render_markdown(run: RunResult) -> str:
    s = run.summary()
    o = s["overall"]
    lines = [
        f"# RAG Evaluation Report - {'PASS' if run.passed else 'FAIL'}",
        "",
        f"- **Run:** `{run.run_id}`  |  **Pipeline:** `{run.pipeline}`  |  **Dataset:** `{run.dataset}`",
        f"- **Judge model:** `{run.judge_model or 'none (deterministic only)'}`  |  "
        f"**Duration:** {run.duration_seconds:.1f}s",
        f"- **Cases:** {s['total_cases']}  |  PASS {o['PASS']}  |  FAIL {o['FAIL']}  |  "
        f"ERROR {o['ERROR']}  |  **Pass rate:** {s['pass_rate']:.0%}",
        "",
        "## Results by suite",
        "",
        "| Suite | PASS | FAIL | ERROR | SKIPPED |",
        "|---|---|---|---|---|",
    ]
    for suite, c in s["per_suite"].items():
        lines.append(f"| {suite} | {c['PASS']} | {c['FAIL']} | {c['ERROR']} | {c['SKIPPED']} |")

    lines += ["", "## Results by metric", "",
              "| Suite | Metric | Type | Threshold | Avg score | Pass rate | PASS | FAIL | ERROR | SKIPPED |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, m in s["per_metric"].items():
        rate = "-" if m["pass_rate"] is None else f"{m['pass_rate']:.0%}"
        lines.append(f"| {m['suite']} | {name} | {m['kind']} | {_fmt(m['threshold'])} | "
                     f"{_fmt(m['avg_score'])} | {rate} | {m['PASS']} | {m['FAIL']} | "
                     f"{m['ERROR']} | {m['SKIPPED']} |")

    problems = [c for c in run.cases if c.status in (FAIL, ERROR)]
    lines += ["", "## Failed / errored cases", ""]
    if not problems:
        lines.append("None.")
    for case in problems:
        lines += [f"### {case.case_id} - {case.status}", "", f"**Query:** {case.query}", "",
                  f"**Answer:** {case.actual_output or '-'}", ""]
        if case.error:
            lines += [f"- Error: {case.error}"]
        for m in case.metrics:
            if m.status in (FAIL, ERROR):
                lines.append(f"- **{m.suite}/{m.metric}** {m.status} "
                             f"(score {_fmt(m.score)} / threshold {_fmt(m.threshold)}): {m.reason}")
        lines.append("")
    return "\n".join(lines) + "\n"


def write_reports(run: RunResult, output_dir: Path) -> dict[str, Path]:
    run_dir = output_dir / run.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": write_json(run, run_dir / "results.json"),
        "csv": write_csv(run, run_dir / "results.csv"),
        "markdown": run_dir / "report.md",
    }
    paths["markdown"].write_text(render_markdown(run), encoding="utf-8")
    # Convenience copy so CI can always find the newest report at a fixed path.
    (output_dir / "latest.md").write_text(paths["markdown"].read_text(encoding="utf-8"), encoding="utf-8")
    (output_dir / "latest.json").write_text(paths["json"].read_text(encoding="utf-8"), encoding="utf-8")
    for kind, p in paths.items():
        log.info("Report (%s): %s", kind, p)
    return paths


def print_console_summary(run: RunResult) -> None:
    s = run.summary()
    width = 92
    print("\n" + "=" * width)
    print(f" RAG EVALUATION  |  {run.pipeline}  |  {s['total_cases']} cases  |  "
          f"pass rate {s['pass_rate']:.0%}  |  {'PASS' if run.passed else 'FAIL'}")
    print("=" * width)
    header = f" {'Case':<8} {'Status':<7} " + " ".join(f"{x:<11}" for x in run.suites)
    print(header)
    print("-" * width)
    for case in run.cases:
        print(f" {case.case_id:<8} {case.status:<7} "
              + " ".join(f"{case.suite_status(x):<11}" for x in run.suites))
    print("-" * width)
    print(f" {'Metric':<24} {'Type':<14} {'Thresh':>6} {'Avg':>6} {'Pass rate':>10}")
    for name, m in s["per_metric"].items():
        rate = "-" if m["pass_rate"] is None else f"{m['pass_rate']:.0%}"
        print(f" {name:<24} {m['kind']:<14} {_fmt(m['threshold']):>6} "
              f"{_fmt(m['avg_score']):>6} {rate:>10}")
    print("=" * width + "\n")
