"""Evaluation Runner for Custom Compass RAG Pipeline.

Executes test cases from compass_test_cases.csv against CustomCompassRAGAdapter,
measures DeepEval RAG metrics (Faithfulness, Answer Relevancy, Contextual Precision/Recall,
plus deterministic checks for source hit rate, keyword coverage, and latency),
and generates structured reports (JSON, CSV, Markdown) with failure analysis.

Usage:
    python evaluate_compass_rag.py
    python evaluate_compass_rag.py --no-llm
    python evaluate_compass_rag.py --connection-mode direct
    python evaluate_compass_rag.py --connection-mode http
    python evaluate_compass_rag.py --dataset data/compass_test_cases.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

# Ensure DeepEval-framework root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import SUITES, load_settings
from evaluation.data_loader import load_test_cases
from evaluation.evaluator import RAGEvaluator, RunResult
from evaluation.reporter import print_console_summary, write_reports
from pipeline.compass_rag_adapter import CustomCompassRAGAdapter
from utils.logger import get_logger

log = get_logger("evaluate_compass_rag")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Custom Compass RAG Pipeline with DeepEval."
    )
    parser.add_argument(
        "--dataset",
        default="data/compass_test_cases.csv",
        help="Path to CSV/JSON test dataset (default: data/compass_test_cases.csv)",
    )
    parser.add_argument(
        "--connection-mode",
        "--mode",
        dest="connection_mode",
        choices=["auto", "direct", "http"],
        default="auto",
        help="Connection method for Custom Compass RAG (default: auto)",
    )
    parser.add_argument(
        "--codebase-path",
        default=r"C:\Users\mgarikap\OneDrive - Catalyst Brands\Documents\aws-latest-rag",
        help="Path to aws-latest-rag codebase for direct in-process callable",
    )
    parser.add_argument(
        "--api-url",
        "--endpoint",
        dest="api_url",
        default="http://localhost:8000/ask",
        help="HTTP API endpoint for microservice (default: http://localhost:8000/ask)",
    )
    parser.add_argument(
        "--suite",
        action="append",
        choices=SUITES,
        help="Evaluation suite to run: retrieval, generation, end_to_end (default: all)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Run deterministic checks only (skips Bedrock LLM judge)",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Output directory for reports (default: reports/)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=25,
        help="Number of candidate chunks retrieved from vector search (default: 25)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Number of final passages retained after Bedrock reranking (default: 5)",
    )
    parser.add_argument(
        "--limit",
        "-n",
        type=int,
        default=None,
        help="Limit number of test cases to run (e.g. --limit 2)",
    )
    return parser.parse_args(argv)


def run_compass_evaluation(args: argparse.Namespace) -> int:
    """Run full evaluation suite on CustomCompassRAGAdapter."""
    settings = load_settings()

    # Determine whether LLM judge is usable
    include_llm = not args.no_llm
    if include_llm and not settings.has_judge_credentials:
        log.warning(
            "AWS Bedrock credentials not detected for judge '%s'. "
            "Switching to deterministic checks (--no-llm mode).",
            settings.eval_model,
        )
        include_llm = False

    log.info("Loading test cases from: %s", args.dataset)
    cases = load_test_cases(args.dataset, limit=args.limit)
    if not cases:
        log.error("No test cases found in %s", args.dataset)
        return 2

    # Initialize adapter
    adapter = CustomCompassRAGAdapter(
        codebase_path=args.codebase_path,
        connection_mode=args.connection_mode,
        api_url=args.api_url,
        top_k=args.top_k,
        top_n=args.top_n,
    )

    # Initialize evaluator
    evaluator = RAGEvaluator(
        settings=settings,
        pipeline=adapter,
        suites=args.suite,
        include_llm=include_llm,
    )

    log.info(
        "Starting evaluation: %d cases, suites=%s, include_llm=%s",
        len(cases),
        args.suite or list(SUITES),
        include_llm,
    )

    dataset_name = Path(args.dataset).name
    run_result: RunResult = evaluator.run(cases, dataset_name=dataset_name)

    # Write reports
    out_dir = Path(args.output_dir)
    write_reports(run_result, out_dir)

    # Print summary
    print_console_summary(run_result)

    # Print additional structured failure analysis if any failed
    failed_cases = [c for c in run_result.cases if c.status != "PASS"]
    if failed_cases:
        print("\n" + "=" * 80)
        print("  FAILURE ANALYSIS SUMMARY")
        print("=" * 80)
        for fc in failed_cases:
            print(f"\n[Case ID: {fc.case_id}] - Query: '{fc.query}'")
            print(f"Status: {fc.status}")
            if fc.error:
                print(f"  Error: {fc.error}")
            for m in fc.metrics:
                if m.status in ("FAIL", "ERROR"):
                    print(
                        f"  Metric Failed: {m.metric} ({m.suite}) - Score: {m.score} "
                        f"(Threshold: {m.threshold}) | Reason: {m.reason}"
                    )
        print("=" * 80 + "\n")
    else:
        print("\n" + "=" * 80)
        print(f"  ALL {len(run_result.cases)} TEST CASES PASSED SUCCESSFULLY!")
        print("=" * 80 + "\n")

    return 0 if run_result.passed else 1


def main(argv=None) -> int:
    args = parse_args(argv)
    return run_compass_evaluation(args)


if __name__ == "__main__":
    sys.exit(main())
