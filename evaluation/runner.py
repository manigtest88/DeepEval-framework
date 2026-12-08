"""Reusable Evaluation Runner for DeepEval & Bedrock AgentCore.

Supports:
    python -m evaluation.runner
    python -m evaluation.runner --limit 2
    python -m evaluation.runner --suite end_to_end
    python -m evaluation.runner --dataset data/compass_test_cases.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Opt out of DeepEval telemetry in automated runs
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import SUITES, load_settings
from evaluation.data_loader import DatasetError, load_test_cases
from evaluation.evaluator import RAGEvaluator
from evaluation.reporter import print_console_summary, write_reports
from pipeline.base import load_pipeline
from utils.logger import get_logger

log = get_logger("runner")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DeepEval evaluation against live Amazon Bedrock AgentCore agent."
    )
    parser.add_argument(
        "--dataset",
        help="Path to JSON/CSV test case file (default: EVAL_DATASET)",
    )
    parser.add_argument(
        "--pipeline",
        help="Dotted path to adapter 'module:Class' (default: RAG_PIPELINE)",
    )
    parser.add_argument(
        "--config",
        help="Path to threshold YAML (default: EVAL_CONFIG)",
    )
    parser.add_argument(
        "--suite",
        action="append",
        choices=SUITES,
        help="Evaluation suite to run: retrieval, generation, or end_to_end (repeatable)",
    )
    parser.add_argument(
        "--tags",
        nargs="+",
        help="Only run test cases matching any of these tags",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of test cases to run (e.g. --limit 2)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM-judged metrics; run deterministic checks only",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory to save evaluation reports (default: reports/)",
    )
    parser.add_argument(
        "--profile",
        help="AWS profile name to use",
    )
    parser.add_argument(
        "--region",
        help="AWS region (overrides AWS_REGION)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.profile:
        os.environ["AWS_PROFILE"] = args.profile
    if args.region:
        os.environ["AWS_REGION"] = args.region

    try:
        settings = load_settings(args.config)
        include_llm = not args.no_llm

        if include_llm and not settings.has_judge_credentials:
            log.error(
                "No AWS Bedrock credentials found for judge '%s' in region '%s'. "
                "Check AWS credentials or run with --no-llm.",
                settings.eval_model,
                settings.aws_region,
            )
            return 2

        pipeline = load_pipeline(args.pipeline or settings.pipeline_path)
        dataset_path = args.dataset or settings.dataset_path
        cases = load_test_cases(dataset_path, tags=args.tags, limit=args.limit)

        if not cases:
            log.error("No test cases loaded (check --dataset / --tags / --limit).")
            return 2

    except (DatasetError, FileNotFoundError, ImportError, TypeError, ValueError) as exc:
        log.error("Setup or configuration failed: %s", exc)
        return 2

    log.info(
        "Starting evaluation: %d test case(s) using pipeline '%s' and judge '%s'",
        len(cases),
        getattr(pipeline, "name", settings.pipeline_path),
        settings.eval_model if include_llm else "None (deterministic only)",
    )

    evaluator = RAGEvaluator(settings, pipeline, suites=args.suite, include_llm=include_llm)
    run = evaluator.run(cases, dataset_name=os.path.basename(str(dataset_path)))

    output_dir = Path(args.output_dir) if args.output_dir else settings.reports_dir
    reports = write_reports(run, output_dir)
    print_console_summary(run)

    log.info("Reports generated in: %s", output_dir / run.run_id)
    return 0 if run.passed else 1


if __name__ == "__main__":
    sys.exit(main())
