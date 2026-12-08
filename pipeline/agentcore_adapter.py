"""Bedrock AgentCore Pipeline Adapter for DeepEval.

Integrates the deployed Amazon Bedrock AgentCore agent (harness or runtime)
with the DeepEval evaluation framework.
"""

from __future__ import annotations

from agentcore_client import AgentCoreClient
from pipeline.base import RAGPipeline, RAGResponse
from utils.logger import get_logger

log = get_logger("agentcore_adapter")


class AgentCorePipeline(RAGPipeline):
    """DeepEval pipeline adapter for Amazon Bedrock AgentCore."""

    name = "amazon-bedrock-agentcore"

    def __init__(
        self,
        region_name: str | None = None,
        harness_arn: str | None = None,
        runtime_arn: str | None = None,
        profile_name: str | None = None,
        timeout: int = 120,
        preserve_session: bool = False,
    ):
        self.client = AgentCoreClient(
            region_name=region_name,
            harness_arn=harness_arn,
            runtime_arn=runtime_arn,
            profile_name=profile_name,
            timeout=timeout,
            preserve_session=preserve_session,
        )

    def start_session(self, session_id: str | None = None) -> str:
        """Start a new persistent session across turns."""
        return self.client.start_session(session_id)

    def reset_session(self) -> None:
        """Reset the active session."""
        self.client.reset_session()

    @property
    def current_session_id(self) -> str | None:
        return self.client.current_session_id

    def run(self, query: str, session_id: str | None = None) -> RAGResponse:
        """Execute query against Bedrock AgentCore and return standard RAGResponse."""
        resp = self.client.invoke(query, session_id=session_id)
        return RAGResponse(
            answer=resp.answer,
            retrieved_contexts=resp.retrieved_contexts,
            source_ids=resp.source_ids,
            metadata={
                "session_id": resp.session_id,
                "latency_seconds": resp.latency_seconds,
                **resp.metadata,
            },
        )
