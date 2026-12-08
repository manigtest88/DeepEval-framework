"""Smoke and unit tests for CustomCompassRAGAdapter.

Verifies:
1. Adapter instantiation and configuration.
2. load_pipeline factory resolution (both pipeline. and adapters. paths).
3. Response parsing and DeepEval schema mapping (actual_output, retrieval_context, source_ids).
4. Direct in-process and HTTP connection modes.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from pipeline.base import RAGResponse, load_pipeline
from pipeline.compass_rag_adapter import CustomCompassRAGAdapter


def test_factory_load_pipeline():
    """Verify that load_pipeline successfully resolves CustomCompassRAGAdapter."""
    adapter_pipeline = load_pipeline("pipeline.compass_rag_adapter:CustomCompassRAGAdapter")
    assert isinstance(adapter_pipeline, CustomCompassRAGAdapter)
    assert adapter_pipeline.name == "custom-compass-rag"

    adapter_alias = load_pipeline("adapters.compass_rag_adapter:CustomCompassRAGAdapter")
    assert isinstance(adapter_alias, CustomCompassRAGAdapter)
    assert adapter_alias.name == "custom-compass-rag"


def test_response_parsing_and_schema_mapping():
    """Verify direct answer + detailedExplanation combination and excerpt extraction."""
    adapter = CustomCompassRAGAdapter(connection_mode="auto")

    raw_mock = {
        "query": "What tools are recommended for picking?",
        "directAnswer": "Use a Mobile Warrior device, 4” Mobile Printer with label paper, and a cart.",
        "detailedExplanation": "Associates should carry these to ensure prompt fulfillment.",
        "keyRules": ["Keep printer charged"],
        "citations": [
            {
                "sourceDocument": "EnterpriseFulfillmentBestPractices.pdf",
                "sectionTitle": "Equipment",
                "pageNumber": 1,
            }
        ],
        "matchedExcerpts": [
            {
                "chunk_id": "c1",
                "document_id": "EnterpriseFulfillmentBestPractices.pdf",
                "section_title": "Equipment",
                "page_number": 1,
                "chunk_text": "Recommended tools: Mobile Warrior, 4” Mobile Printer, cart with shopping bags.",
                "score": 0.95,
                "retrieval_score": 0.82,
            }
        ],
    }

    parsed: RAGResponse = adapter._parse_response(raw_mock, latency=1.23, mode_used="direct")

    # Check combined answer
    assert "Mobile Warrior" in parsed.answer
    assert "Associates should carry these" in parsed.answer

    # Check retrieved contexts
    assert len(parsed.retrieved_contexts) == 1
    assert "Recommended tools: Mobile Warrior" in parsed.retrieved_contexts[0]

    # Check source IDs
    assert parsed.source_ids == ["EnterpriseFulfillmentBestPractices.pdf"]

    # Check metadata
    assert parsed.metadata["connection_mode"] == "direct"
    assert parsed.metadata["latency_seconds"] == 1.23
    assert len(parsed.metadata["citations"]) == 1
    assert parsed.metadata["top_k"] == 25
    assert parsed.metadata["top_n"] == 5
    assert parsed.metadata["excerpts_metadata"][0]["score"] == 0.95
    assert parsed.metadata["excerpts_metadata"][0]["retrieval_score"] == 0.82


def test_adapter_run_query():
    """Verify end-to-end execution of a query through the adapter."""
    adapter = CustomCompassRAGAdapter(connection_mode="auto", fallback_enabled=True)
    response = adapter.run("What tools are recommended for picking?")

    assert isinstance(response, RAGResponse)
    assert response.answer, "Answer must not be empty"
    assert len(response.retrieved_contexts) > 0, "At least one context chunk should be retrieved"
    assert len(response.source_ids) > 0, "Source document IDs must be populated"
    assert "latency_seconds" in response.metadata
    assert "top_k" in response.metadata
    assert "top_n" in response.metadata
    assert "excerpts_metadata" in response.metadata


if __name__ == "__main__":
    pytest.main(["-v", str(Path(__file__))])
