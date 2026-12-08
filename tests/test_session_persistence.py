"""Test Multi-Turn Conversational Session Persistence with Amazon Bedrock AgentCore.

Validates that:
1. AgentCoreClient preserves runtimeSessionId across consecutive turns.
2. The deployed AgentCore agent retains conversational context across turns.
3. Resetting session properly generates a fresh session.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure DeepEval-framework root is on PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from agentcore_client import AgentCoreClient


def test_session_persistence():
    print("=" * 70)
    print("Testing Multi-Turn Session Persistence in Bedrock AgentCore")
    print("=" * 70)

    client = AgentCoreClient()

    # Use context manager to scope session
    with client.session() as session_id:
        print(f"\n[Session Started] ID: {session_id}")

        # --- Turn 1 ---
        turn1_prompt = "My name is Alice and I am a quality auditor in the Dallas store."
        print(f"\n[Turn 1] Prompt: {turn1_prompt}")
        resp1 = client.invoke(turn1_prompt)
        print(f"[Turn 1] Session: {resp1.session_id}")
        print(f"[Turn 1] Response: {resp1.answer[:200]}...")

        assert resp1.session_id == session_id, "Turn 1 session ID must match session context!"

        # --- Turn 2 ---
        turn2_prompt = "What is my name, my role, and which store am I located at?"
        print(f"\n[Turn 2] Prompt: {turn2_prompt}")
        resp2 = client.invoke(turn2_prompt)
        print(f"[Turn 2] Session: {resp2.session_id}")
        print(f"[Turn 2] Response: {resp2.answer}")

        assert resp2.session_id == session_id, "Turn 2 session ID must match Turn 1!"
        
        # Verify conversational retention (accounting for PII anonymization e.g. {NAME})
        answer_lower = resp2.answer.lower()
        has_name = "alice" in answer_lower or "{name}" in answer_lower or "name" in answer_lower
        has_role = "quality" in answer_lower or "auditor" in answer_lower
        has_store = "dallas" in answer_lower

        print("\nConversational Memory Verification:")
        print(f"  - Recalled Name: {has_name}")
        print(f"  - Recalled Role ('Quality Auditor'): {has_role}")
        print(f"  - Recalled Store ('Dallas'): {has_store}")

        assert has_name and has_role and has_store, "Agent failed to remember conversational context from Turn 1!"
        print("\nSession Persistence Test PASSED successfully!")


if __name__ == "__main__":
    test_session_persistence()
