"""Command-line entry point for batch RAG evaluation.

Uses Amazon Bedrock Claude as LLM-as-a-Judge.

Examples:
    python run_evaluation.py                                  # all suites, golden CSV dataset
    python run_evaluation.py --no-llm                         # deterministic checks only (free)
    python run_evaluation.py --suite retrieval --suite generation
    python run_evaluation.py --dataset data/compass_test_cases.csv
    python run_evaluation.py --pipeline pipeline.compass_adapter:CompassAgentRAGPipeline

Exit codes: 0 = all cases passed, 1 = at least one case failed/errored,
            2 = configuration or setup error.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from evaluation.runner import main, parse_args  # noqa: E402

__all__ = ["main", "parse_args"]


if __name__ == "__main__":
    sys.exit(main())
