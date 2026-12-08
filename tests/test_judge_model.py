"""Smoke test for Amazon Bedrock DeepEval Judge Model.

Verifies:
Local machine -> AWS authentication -> Bedrock Judge Model -> Model Response.
Separates AgentCore connectivity issues from DeepEval judge model access issues.
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from deepeval.models import AmazonBedrockModel


def test_judge_model_connection():
    """Verify Bedrock Judge Model connectivity via DeepEval's AmazonBedrockModel."""
    model_id = os.getenv("EVAL_MODEL", "us.anthropic.claude-sonnet-4-6")
    region = os.getenv("AWS_REGION", "us-east-1")

    print(f"\n[Smoke Test] Initializing Bedrock Judge Model: {model_id} (Region: {region})")
    judge = AmazonBedrockModel(
        model=model_id,
        region=region,
        generation_kwargs={"temperature": 0},
    )

    prompt = "Reply with exactly the word PASS and nothing else."
    print(f"[Smoke Test] Sending verification prompt to judge model: '{prompt}'")
    output = judge.generate(prompt)

    response_text = output[0] if isinstance(output, tuple) else str(output)
    print("\n--- Judge Model Response ---")
    print(f"Output: {response_text}")
    print("----------------------------\n")

    assert response_text and "PASS" in response_text.upper(), f"Unexpected judge response: {response_text}"
    print("[SUCCESS] Amazon Bedrock Judge Model verified successfully.")


if __name__ == "__main__":
    test_judge_model_connection()
