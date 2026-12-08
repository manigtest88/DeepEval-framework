"""Compass Agent RAG Pipeline Adapter.

Integrates an external RAG application hosted behind Amazon API Gateway with the
evaluation framework. Sends queries to the API Gateway endpoint, captures the
generated answer, retrieved contexts, source IDs, and latency, and transforms
them into RAGResponse objects for metric evaluation.

Configurable via environment variables or constructor arguments:
- COMPASS_API_URL: API Gateway endpoint URL
- COMPASS_API_KEY: x-api-key header value (if required)
- COMPASS_AUTH_TOKEN: Bearer token for Authorization header (if required)
- COMPASS_AWS_SIGV4: Use AWS IAM SigV4 request signing (true/false)
- COMPASS_AWS_REGION: Region for SigV4 (default: AWS_REGION or us-east-1)
- COMPASS_API_TIMEOUT: Request timeout in seconds (default: 30)
- COMPASS_API_RETRIES: Number of retries on network/5xx errors (default: 3)
- COMPASS_REQUEST_QUERY_KEY: JSON key name for the query (default: "query")
- COMPASS_REQUEST_EXTRA_JSON: Extra JSON fields to send in request body
- COMPASS_MOCK_FALLBACK: If true and URL is unset, use mock fallback for offline tests
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from pipeline.base import RAGPipeline, RAGResponse
from utils.logger import get_logger

log = get_logger("compass_adapter")


class CompassAPIError(RuntimeError):
    """Raised when the Compass RAG API Gateway returns an unrecoverable error."""


class CompassAgentRAGPipeline(RAGPipeline):
    name = "compass-agent-rag"

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        auth_token: str | None = None,
        aws_sigv4: bool | None = None,
        aws_region: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        request_query_key: str | None = None,
        extra_payload: dict[str, Any] | None = None,
        mock_fallback: bool | None = None,
    ):
        self.api_url = (
            api_url
            or os.getenv("COMPASS_API_URL")
            or os.getenv("RAG_API_URL")
            or ""
        ).strip()

        self.api_key = api_key or os.getenv("COMPASS_API_KEY", "")
        self.auth_token = auth_token or os.getenv("COMPASS_AUTH_TOKEN", "")

        # AWS IAM SigV4 signing configuration
        env_sigv4 = os.getenv("COMPASS_AWS_SIGV4", "").lower() in ("1", "true", "yes")
        self.aws_sigv4 = aws_sigv4 if aws_sigv4 is not None else env_sigv4
        self.aws_region = (
            aws_region
            or os.getenv("COMPASS_AWS_REGION")
            or os.getenv("AWS_REGION")
            or "us-east-1"
        )

        # Timeouts and retries
        self.timeout = float(timeout or os.getenv("COMPASS_API_TIMEOUT", 30.0))
        self.max_retries = int(max_retries or os.getenv("COMPASS_API_RETRIES", 3))

        # Request payload customization
        self.request_query_key = (
            request_query_key
            or os.getenv("COMPASS_REQUEST_QUERY_KEY", "query")
        )

        extra_env = os.getenv("COMPASS_REQUEST_EXTRA_JSON", "")
        parsed_extra = {}
        if extra_env:
            try:
                parsed_extra = json.loads(extra_env)
            except Exception as e:
                log.warning("Could not parse COMPASS_REQUEST_EXTRA_JSON: %s", e)
        self.extra_payload = extra_payload if extra_payload is not None else parsed_extra

        # Offline fallback for testing when API Gateway endpoint is not yet active
        env_fallback = os.getenv("COMPASS_MOCK_FALLBACK", "").lower() in ("1", "true", "yes")
        self.mock_fallback = mock_fallback if mock_fallback is not None else env_fallback

        # Setup requests session with automatic retries on transient errors
        self.session = requests.Session()
        if self.max_retries > 0:
            retries = Retry(
                total=self.max_retries,
                backoff_factor=1.0,
                status_forcelist=[429, 500, 502, 503, 504],
                raise_on_status=False,
            )
            adapter = HTTPAdapter(max_retries=retries)
            self.session.mount("https://", adapter)
            self.session.mount("http://", adapter)

    def _prepare_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "DeepEval-Compass-Adapter/1.0",
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        return headers

    def _sign_sigv4(self, request_url: str, payload_bytes: bytes, headers: dict[str, str]) -> dict[str, str]:
        """Sign HTTP request headers using AWS SigV4 (for IAM-authenticated API Gateway endpoints)."""
        try:
            import boto3
            from botocore.auth import SigV4Auth
            from botocore.awsrequest import AWSRequest

            session = boto3.Session()
            credentials = session.get_credentials()
            if not credentials:
                log.warning("SigV4 signing enabled but no AWS credentials found in session.")
                return headers

            aws_request = AWSRequest(
                method="POST",
                url=request_url,
                data=payload_bytes,
                headers=headers,
            )
            SigV4Auth(credentials, "execute-api", self.aws_region).add_auth(aws_request)
            return dict(aws_request.headers)
        except Exception as exc:
            log.error("Failed to sign request with AWS SigV4: %s", exc)
            return headers

    def _parse_response_body(self, data: Any) -> tuple[str, list[str], list[str]]:
        """Extract answer, retrieved_contexts, and source_ids from various JSON schemas."""
        if not isinstance(data, dict):
            return str(data), [], []

        # If wrapped under 'body' (common in API Gateway Lambda proxy integration)
        if "body" in data and isinstance(data["body"], (str, dict)):
            body = data["body"]
            if isinstance(body, str):
                try:
                    data = json.loads(body)
                except Exception:
                    data = {"answer": body}
            else:
                data = body

        # 1. Extract Answer
        answer = ""
        for key in ("answer", "response", "output", "result", "message", "content", "text"):
            val = data.get(key)
            if val is not None:
                if isinstance(val, str):
                    answer = val
                    break
                elif isinstance(val, dict) and "text" in val:
                    answer = str(val["text"])
                    break

        if not answer and "data" in data and isinstance(data["data"], dict):
            for key in ("answer", "response", "output", "result"):
                if key in data["data"]:
                    answer = str(data["data"][key])
                    break

        # 2. Extract Retrieved Contexts
        retrieved_contexts: list[str] = []
        raw_contexts = None
        for key in (
            "retrieval_context",
            "retrieved_contexts",
            "contexts",
            "context",
            "retrieved_chunks",
            "chunks",
            "documents",
            "docs",
            "passages",
        ):
            if key in data:
                raw_contexts = data[key]
                break

        if raw_contexts is None and "data" in data and isinstance(data["data"], dict):
            for key in ("retrieval_context", "contexts", "chunks", "documents"):
                if key in data["data"]:
                    raw_contexts = data["data"][key]
                    break

        if isinstance(raw_contexts, list):
            for item in raw_contexts:
                if isinstance(item, str) and item.strip():
                    retrieved_contexts.append(item.strip())
                elif isinstance(item, dict):
                    # Check common document content fields
                    content = (
                        item.get("page_content")
                        or item.get("text")
                        or item.get("content")
                        or item.get("chunk")
                        or str(item)
                    )
                    if content and str(content).strip():
                        retrieved_contexts.append(str(content).strip())

        # 3. Extract Source IDs / Documents
        source_ids: list[str] = []
        raw_sources = None
        for key in ("source_ids", "sources", "source_documents", "documents", "metadata"):
            if key in data:
                raw_sources = data[key]
                break

        if isinstance(raw_sources, list):
            for item in raw_sources:
                if isinstance(item, str) and item.strip():
                    source_ids.append(item.strip())
                elif isinstance(item, dict):
                    src = (
                        item.get("source")
                        or item.get("source_id")
                        or item.get("id")
                        or item.get("filename")
                        or item.get("document_id")
                    )
                    if src:
                        source_ids.append(str(src).strip())

        # Also inspect raw_contexts items for source metadata
        if not source_ids and isinstance(raw_contexts, list):
            for item in raw_contexts:
                if isinstance(item, dict):
                    meta = item.get("metadata") or {}
                    src = meta.get("source") or meta.get("file_name") or item.get("source")
                    if src and str(src).strip() not in source_ids:
                        source_ids.append(str(src).strip())

        return answer, retrieved_contexts, source_ids

    def _run_mock_fallback(self, query: str) -> RAGResponse:
        """Fallback mock for local verification when no live endpoint is configured."""
        log.info("Using mock fallback response for query: %s", query)
        from pipeline.mock_pipeline import MockRAGPipeline
        return MockRAGPipeline().run(query)

    def run(self, query: str) -> RAGResponse:
        """Call the Compass RAG API Gateway endpoint and return a structured RAGResponse."""
        if not self.api_url:
            if self.mock_fallback:
                return self._run_mock_fallback(query)
            raise CompassAPIError(
                "COMPASS_API_URL is not set. Please set COMPASS_API_URL in your .env file "
                "with the Amazon API Gateway endpoint (e.g. "
                "COMPASS_API_URL=https://<api-id>.execute-api.<region>.amazonaws.com/<stage>/query), "
                "or enable COMPASS_MOCK_FALLBACK=true for offline testing."
            )

        payload = {self.request_query_key: query}
        if self.extra_payload:
            payload.update(self.extra_payload)

        payload_bytes = json.dumps(payload).encode("utf-8")
        headers = self._prepare_headers()

        if self.aws_sigv4:
            headers = self._sign_sigv4(self.api_url, payload_bytes, headers)

        start_time = time.perf_counter()
        log.debug("Invoking Compass RAG API at: %s", self.api_url)

        try:
            resp = self.session.post(
                self.api_url,
                data=payload_bytes,
                headers=headers,
                timeout=self.timeout,
            )
        except requests.exceptions.Timeout as exc:
            elapsed = time.perf_counter() - start_time
            log.error("Compass API timed out after %.2fs: %s", elapsed, exc)
            raise CompassAPIError(f"Compass API timed out after {self.timeout}s") from exc
        except requests.exceptions.RequestException as exc:
            log.error("Compass API connection failed: %s", exc)
            raise CompassAPIError(f"Compass API connection error: {exc}") from exc

        elapsed = time.perf_counter() - start_time

        if resp.status_code >= 400:
            error_msg = (
                f"Compass API returned HTTP {resp.status_code}: {resp.text[:500]}"
            )
            log.error(error_msg)
            raise CompassAPIError(error_msg)

        try:
            data = resp.json()
        except Exception as exc:
            log.error("Compass API returned non-JSON response: %s", resp.text[:200])
            raise CompassAPIError(f"Compass API response is not valid JSON: {exc}") from exc

        answer, retrieved_contexts, source_ids = self._parse_response_body(data)

        if not answer:
            log.warning("No answer field extracted from Compass API response for query: %s", query)

        log.debug(
            "Compass API returned answer (%d chars), %d context chunk(s), %d source(s) in %.2fs",
            len(answer),
            len(retrieved_contexts),
            len(source_ids),
            elapsed,
        )

        return RAGResponse(
            answer=answer,
            retrieved_contexts=retrieved_contexts,
            source_ids=source_ids,
            metadata={
                "status_code": resp.status_code,
                "latency_seconds": elapsed,
                "api_url": self.api_url,
            },
        )
