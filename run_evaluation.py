"""Command-line entry point for batch RAG evaluation.

Exclusively uses Amazon Bedrock Claude 3.5 Sonnet v2 as LLM-as-a-Judge.

Examples:
    python run_evaluation.py                                  # all suites, golden CSV dataset
    python run_evaluation.py --no-llm                         # deterministic bot checks only (free)
    python run_evaluation.py --suite retrieval --suite generation
    python run_evaluation.py --dataset data/compass_test_cases.csv
    python run_evaluation.py --pipeline pipeline.compass_adapter:CompassAgentRAGPipeline

Exit codes: 0 = all cases passed, 1 = at least one case failed/errored,
            2 = configuration or setup error.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from config.settings import SUITES, load_settings  # noqa: E402
from evaluation.data_loader import DatasetError, load_test_cases  # noqa: E402
from evaluation.evaluator import RAGEvaluator  # noqa: E402
from evaluation.reporter import print_console_summary, write_reports  # noqa: E402
from pipeline.base import load_pipeline  # noqa: E402
from utils.logger import get_logger  # noqa: E402

log = get_logger("cli")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Compass Agent RAG with Bedrock Claude 3.5 Sonnet v2.")
    parser.add_argument("--dataset", help="JSON/CSV test case file (default: EVAL_DATASET)")
    parser.add_argument("--pipeline", help="Adapter as 'module:Class' (default: RAG_PIPELINE)")
    parser.add_argument("--config", help="Threshold YAML (default: EVAL_CONFIG)")
    parser.add_argument("--suite", action="append", choices=SUITES,
                        help="Suite to run; repeat for several (default: all)")
    parser.add_argument("--tags", nargs="+", help="Only run test cases with any of these tags")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test cases to run")
    parser.add_argument("--no-llm", action="store_true",
                        help="Skip LLM-judged metrics; run deterministic checks only")
    parser.add_argument("--output-dir", help="Where to write reports (default: reports/)")
    parser.add_argument("--profile", help="AWS profile name to use")
    parser.add_argument("--region", help="AWS region (overrides AWS_REGION)")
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
                "Set AWS credentials or run with --no-llm.",
                settings.eval_model,
                settings.aws_region,
            )
            return 2

        pipeline = load_pipeline(args.pipeline or settings.pipeline_path)
        dataset_path = args.dataset or settings.dataset_path
        cases = load_test_cases(dataset_path, tags=args.tags, limit=args.limit)
        if not cases:
            log.error("No test cases to run (check --dataset / --tags).")
            return 2
    except (DatasetError, FileNotFoundError, ImportError, TypeError, ValueError) as exc:
        log.error("Setup failed: %s", exc)
        return 2

    evaluator = RAGEvaluator(settings, pipeline, suites=args.suite, include_llm=include_llm)
    run = evaluator.run(cases, dataset_name=os.path.basename(str(dataset_path)))

    output_dir = Path(args.output_dir) if args.output_dir else settings.reports_dir
    write_reports(run, output_dir)
    print_console_summary(run)
    return 0 if run.passed else 1


if __name__ == "__main__":
    sys.exit(main())
