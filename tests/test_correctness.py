"""Single-case End-to-End Correctness Smoke Test.

Verifies:
One test case from Golden Dataset
   ↓
Live Amazon Bedrock AgentCore
   ↓
Actual response & retrieval context
   ↓
DeepEval LLMTestCase
   ↓
Bedrock Judge Model (Claude Sonnet 4-6)
   ↓
GEval Correctness Score + Reason + Pass/Fail
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from config.settings import load_settings
from evaluation.data_loader import load_test_cases
from evaluation.test_case_builder import build_llm_test_case
from metrics.llm_metrics import answer_correctness
from pipeline.base import load_pipeline


def test_single_correctness():
    settings = load_settings()
    pipeline = load_pipeline(settings.pipeline_path)

    # Load the first case from the dataset
    cases = load_test_cases(settings.dataset_path)
    assert cases, "No test cases found in dataset"
    first_case = cases[0]

    print(f"\n[E2E Smoke Test] Running Test Case: {first_case.id}")
    print(f"Query           : {first_case.query}")
    print(f"Expected Output : {first_case.expected_output}")

    # Step 1: Invoke live AgentCore agent
    response = pipeline.run(first_case.query)
    print(f"\n[AgentCore Response]")
    print(f"Actual Output   : {response.answer}")
    print(f"Retrieved Chunks: {len(response.retrieved_contexts)}")
    print(f"Sources         : {response.source_ids}")

    # Step 2: Build DeepEval LLMTestCase
    test_case = build_llm_test_case(first_case, response)

    # Step 3: Run GEval Correctness metric
    threshold = float(settings.metric_config("end_to_end", "answer_correctness").get("threshold", 0.6))
    metric = answer_correctness(settings, threshold)

    print(f"\n[Bedrock Judge Evaluation]")
    print(f"Judge Model     : {settings.eval_model} (Region: {settings.aws_region})")
    print(f"Threshold       : {threshold}")
    print("Evaluating correctness with GEval...")

    metric.measure(test_case)

    print(f"\n[Result]")
    print(f"Score           : {metric.score}")
    print(f"Success         : {metric.is_successful()}")
    print(f"Reason          : {metric.reason}")

    assert metric.score is not None, "Evaluation score was not generated"
    assert metric.is_successful(), f"Test case failed: score {metric.score} < threshold {threshold}"
    print(f"\n[SUCCESS] Single-case end-to-end evaluation PASSED (Score: {metric.score}).")


if __name__ == "__main__":
    test_single_correctness()
