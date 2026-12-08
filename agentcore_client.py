"""AgentCore Client Module.

Handles communication with Amazon Bedrock AgentCore Runtime / Harness.
Provides robust session management, payload construction, event stream parsing,
and extraction of final answers, retrieval contexts, and source documents.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from dotenv import load_dotenv

load_dotenv()

from utils.logger import get_logger

log = get_logger("agentcore_client")


class AgentCoreError(RuntimeError):
    """Base exception for AgentCore invocation failures."""


class AgentCoreAuthError(AgentCoreError):
    """Raised on authentication or permission issues (AccessDeniedException, expired token)."""


class AgentCoreInvocationError(AgentCoreError):
    """Raised when the AgentCore invocation fails at runtime."""


@dataclass
class AgentCoreResponse:
    """Detailed response returned from an AgentCore invocation."""

    answer: str
    retrieved_contexts: list[str] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)
    latency_seconds: float = 0.0
    session_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class AgentCoreClient:
    """Client for invoking deployed Amazon Bedrock AgentCore agents."""

    def __init__(
        self,
        region_name: str | None = None,
        harness_arn: str | None = None,
        runtime_arn: str | None = None,
        profile_name: str | None = None,
        timeout: int = 120,
        preserve_session: bool = False,
    ):
        self.region_name = (
            region_name
            or os.getenv("AWS_REGION")
            or os.getenv("AWS_DEFAULT_REGION")
            or "us-east-1"
        )
        self.harness_arn = (
            harness_arn
            or os.getenv("AGENTCORE_HARNESS_ARN")
            or ""
        ).strip()
        self.runtime_arn = (
            runtime_arn
            or os.getenv("AGENT_RUNTIME_ARN")
            or ""
        ).strip()
        self.profile_name = profile_name or os.getenv("AWS_PROFILE") or None
        self.timeout = timeout
        self.preserve_session = preserve_session
        self._active_session_id: str | None = None

        self._client = self._init_client()

    @property
    def current_session_id(self) -> str | None:
        """Return the current active session ID, if any."""
        return self._active_session_id

    def start_session(self, session_id: str | None = None) -> str:
        """Start a new persistent session or adopt an existing session_id.
        
        Subsequent calls to invoke() will reuse this session_id across turns.
        """
        self._active_session_id = session_id or str(uuid.uuid4())
        log.info("AgentCore session started: %s", self._active_session_id)
        return self._active_session_id

    def reset_session(self) -> None:
        """Clear active session ID, resetting conversational state for subsequent turns."""
        if self._active_session_id:
            log.info("AgentCore session reset (ended %s)", self._active_session_id)
        self._active_session_id = None

    def end_session(self) -> None:
        """Alias for reset_session."""
        self.reset_session()

    @contextmanager
    def session(self, session_id: str | None = None) -> Generator[str, None, None]:
        """Context manager for scoping multi-turn conversations.
        
        Example:
            with client.session() as sid:
                client.invoke("Turn 1 prompt")
                client.invoke("Turn 2 follow-up")
        """
        previous_session = self._active_session_id
        active = self.start_session(session_id)
        try:
            yield active
        finally:
            self._active_session_id = previous_session

    def _init_client(self):
        """Create a bedrock-agentcore boto3 client with proper timeouts."""
        boto_kwargs: dict[str, Any] = {"region_name": self.region_name}
        if self.profile_name:
            session = boto3.Session(profile_name=self.profile_name)
        else:
            session = boto3.Session()

        config = Config(
            connect_timeout=15,
            read_timeout=self.timeout,
            retries={"max_attempts": 3, "mode": "standard"},
        )
        return session.client("bedrock-agentcore", config=config, **boto_kwargs)

    def invoke(
        self,
        prompt: str,
        session_id: str | None = None,
        preserve_session: bool | None = None,
    ) -> AgentCoreResponse:
        """Invoke the deployed AgentCore agent and return the parsed AgentCoreResponse.
        
        Session resolution order:
        1. Explicitly passed `session_id`.
        2. Active session if `start_session()` was called or `preserve_session` is enabled.
        3. A newly generated UUID.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        should_preserve = (
            preserve_session if preserve_session is not None else self.preserve_session
        )

        if session_id:
            runtime_session_id = session_id
            if should_preserve:
                self._active_session_id = runtime_session_id
        elif self._active_session_id:
            runtime_session_id = self._active_session_id
        else:
            runtime_session_id = str(uuid.uuid4())
            if should_preserve:
                self._active_session_id = runtime_session_id

        start_time = time.perf_counter()

        log.info(
            "Invoking AgentCore (Session: %s, Region: %s)",
            runtime_session_id,
            self.region_name,
        )

        # Prefer invoke_harness if harness_arn is configured, or fall back to invoke_agent_runtime
        if self.harness_arn:
            return self._invoke_via_harness(prompt, runtime_session_id, start_time)
        elif self.runtime_arn:
            return self._invoke_via_runtime(prompt, runtime_session_id, start_time)
        else:
            raise AgentCoreError(
                "Neither AGENTCORE_HARNESS_ARN nor AGENT_RUNTIME_ARN is configured."
            )

    def _invoke_via_harness(
        self, prompt: str, session_id: str, start_time: float
    ) -> AgentCoreResponse:
        """Invoke via client.invoke_harness."""
        messages = [
            {"role": "user", "content": [{"text": prompt.strip()}]}
        ]

        try:
            resp = self._client.invoke_harness(
                harnessArn=self.harness_arn,
                runtimeSessionId=session_id,
                messages=messages,
            )
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "Unknown")
            msg = exc.response.get("Error", {}).get("Message", str(exc))
            if code in ("AccessDeniedException", "UnrecognizedClientException", "ExpiredTokenException"):
                raise AgentCoreAuthError(f"AWS Auth Error ({code}): {msg}") from exc
            raise AgentCoreInvocationError(f"AgentCore Harness invocation failed ({code}): {msg}") from exc
        except Exception as exc:
            raise AgentCoreInvocationError(f"Unexpected error calling AgentCore Harness: {exc}") from exc

        # Parse event stream
        answer_parts: list[str] = []
        retrieved_contexts: list[str] = []
        source_ids: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_result_parts: list[str] = []
        metadata: dict[str, Any] = {"session_id": session_id}

        stream = resp.get("stream", [])
        for event in stream:
            # Handle assistant text delta
            if "contentBlockDelta" in event:
                delta = event["contentBlockDelta"].get("delta", {})
                if "text" in delta:
                    answer_parts.append(delta["text"])
                # Handle streamed toolResult chunks (accumulate parts)
                tool_result_items = delta.get("toolResult")
                if isinstance(tool_result_items, list):
                    for item in tool_result_items:
                        if isinstance(item, dict) and "text" in item:
                            tool_result_parts.append(item["text"])

            elif "contentBlockStart" in event:
                start_block = event["contentBlockStart"].get("start", {})
                if "toolUse" in start_block:
                    tool_calls.append(start_block["toolUse"])

            elif "contentBlockStop" in event:
                # If we accumulated toolResult fragments, parse the complete JSON now
                if tool_result_parts:
                    full_tool_result = "".join(tool_result_parts)
                    self._extract_retrieval_data(full_tool_result, retrieved_contexts, source_ids)
                    tool_result_parts.clear()

            elif "metadata" in event:
                metadata["execution_metadata"] = event["metadata"]

        # Final check if any tool result parts remained unparsed
        if tool_result_parts:
            full_tool_result = "".join(tool_result_parts)
            self._extract_retrieval_data(full_tool_result, retrieved_contexts, source_ids)

        elapsed = time.perf_counter() - start_time
        final_answer = "".join(answer_parts).strip()

        log.info(
            "AgentCore Harness responded in %.2fs (Answer length: %d chars, Contexts: %d, Sources: %d)",
            elapsed,
            len(final_answer),
            len(retrieved_contexts),
            len(source_ids),
        )

        return AgentCoreResponse(
            answer=final_answer,
            retrieved_contexts=retrieved_contexts,
            source_ids=source_ids,
            latency_seconds=elapsed,
            session_id=session_id,
            metadata=metadata,
        )

    def _invoke_via_runtime(
        self, prompt: str, session_id: str, start_time: float
    ) -> AgentCoreResponse:
        """Invoke via client.invoke_agent_runtime for direct runtime endpoints."""
        payload_bytes = json.dumps({"prompt": prompt.strip()}).encode("utf-8")
        try:
            resp = self._client.invoke_agent_runtime(
                agentRuntimeArn=self.runtime_arn,
                runtimeSessionId=session_id,
                contentType="application/json",
                accept="application/json",
                payload=payload_bytes,
            )
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "Unknown")
            msg = exc.response.get("Error", {}).get("Message", str(exc))
            if code in ("AccessDeniedException", "UnrecognizedClientException", "ExpiredTokenException"):
                raise AgentCoreAuthError(f"AWS Auth Error ({code}): {msg}") from exc
            raise AgentCoreInvocationError(f"AgentCore Runtime invocation failed ({code}): {msg}") from exc

        elapsed = time.perf_counter() - start_time
        raw_body = resp.get("response").read()
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            data = raw_body.decode("utf-8")

        answer = ""
        retrieved_contexts: list[str] = []
        source_ids: list[str] = []

        if isinstance(data, dict):
            for k in ("answer", "response", "output", "result", "message"):
                if k in data and isinstance(data[k], str):
                    answer = data[k]
                    break
            if not answer:
                answer = str(data)
        else:
            answer = str(data)

        return AgentCoreResponse(
            answer=answer,
            retrieved_contexts=retrieved_contexts,
            source_ids=source_ids,
            latency_seconds=elapsed,
            session_id=session_id,
            metadata={"raw_response": data},
        )

    def _extract_retrieval_data(
        self, raw_text: str, retrieved_contexts: list[str], source_ids: list[str]
    ) -> None:
        """Parse retrievalResults from toolResult JSON."""
        try:
            parsed = json.loads(raw_text)
            results = parsed.get("retrievalResults", [])
            for res in results:
                content = res.get("content", {})
                if isinstance(content, dict) and "text" in content:
                    text = content["text"].strip()
                    if text and text not in retrieved_contexts:
                        retrieved_contexts.append(text)
                meta = res.get("metadata", {})
                doc_id = meta.get("file_name") or res.get("documentId")
                if doc_id and str(doc_id) not in source_ids:
                    source_ids.append(str(doc_id))
        except Exception:
            pass


# Global singleton client instance
_default_client: AgentCoreClient | None = None


def get_agentcore_client() -> AgentCoreClient:
    global _default_client
    if _default_client is None:
        _default_client = AgentCoreClient()
    return _default_client


def invoke_agent(prompt: str, session_id: str | None = None) -> str:
    """Convenience function: invoke agent and return the final text response."""
    client = get_agentcore_client()
    response = client.invoke(prompt, session_id=session_id)
    return response.answer
