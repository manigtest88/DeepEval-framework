"""Smoke test for Amazon Bedrock AgentCore connection.

Verifies:
Local machine -> AWS authentication -> Bedrock AgentCore Runtime/Harness -> Agent Response.
Can be executed directly via Python or pytest independently of DeepEval judge model.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from agentcore_client import get_agentcore_client


def test_agentcore_connection():
    """Verify live AgentCore agent invocation and response parsing."""
    client = get_agentcore_client()
    test_prompt = "What should I do with liquidation merchandise found after the PID is closed?"
    print(f"\n[Smoke Test] Sending query to AgentCore: {test_prompt}")

    response = client.invoke(test_prompt)

    print("\n--- AgentCore Response ---")
    print(f"Session ID : {response.session_id}")
    print(f"Latency    : {response.latency_seconds:.2f}s")
    print(f"Answer     : {response.answer}")
    print(f"Contexts   : {len(response.retrieved_contexts)} chunk(s) retrieved")
    if response.retrieved_contexts:
        print(f"Sample ctx : {response.retrieved_contexts[0][:150]}...")
    print(f"Sources    : {response.source_ids}")
    print("--------------------------\n")

    assert response.answer, "Agent response answer should not be empty"
    print("[SUCCESS] AgentCore connection and response parsing verified successfully.")


if __name__ == "__main__":
    test_agentcore_connection()
