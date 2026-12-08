"""Unit tests for Compass Agent RAG Adapter and CSV test dataset."""

import pytest
from unittest.mock import MagicMock, patch

from evaluation.data_loader import load_test_cases
from pipeline.compass_adapter import CompassAgentRAGPipeline, CompassAPIError


def test_compass_dataset_loading():
    cases = load_test_cases("data/compass_test_cases.csv")
    assert len(cases) == 10
    ids = [c.id for c in cases]
    assert ids == [f"COM{i:03d}" for i in range(1, 11)]

    # Check case COM001
    c1 = cases[0]
    assert "liquidation merchandise found after the PID is closed" in c1.query
    assert "Place the liquidation merchandise back on the sales floor" in c1.expected_output
    assert c1.expected_sources == ["ISOFAQ.pdf"]
    assert len(c1.required_keywords) == 3
    assert "PID is closed" in c1.required_keywords
    assert "merchandise returns to sales floor" in c1.required_keywords

    # Check case COM003
    c3 = cases[2]
    assert c3.id == "COM003"
    assert c3.expected_sources == ["EnterpriseFulfillmentBestPractices.pdf"]
    assert "BOPIS" in c3.required_keywords

    # Check case COM006
    c6 = cases[5]
    assert c6.id == "COM006"
    assert c6.expected_sources == ["Return_Scenarios.pdf"]
    assert "receipt lookup first" in c6.required_keywords


def test_compass_adapter_response_parsing():
    adapter = CompassAgentRAGPipeline(api_url="https://mock-gateway.amazonaws.com/prod/query")

    # Format 1: Direct keys
    raw_json_1 = {
        "answer": "Place it back on sales floor.",
        "retrieval_context": ["Chunk 1 text", "Chunk 2 text"],
        "source_ids": ["ISOFAQ.pdf"],
    }
    ans, ctx, src = adapter._parse_response_body(raw_json_1)
    assert ans == "Place it back on sales floor."
    assert ctx == ["Chunk 1 text", "Chunk 2 text"]
    assert src == ["ISOFAQ.pdf"]

    # Format 2: Nested Lambda proxy body
    raw_json_2 = {
        "statusCode": 200,
        "body": {
            "output": "Take it to the HWAA.",
            "contexts": [{"text": "HWAA policy"}, {"text": "Waste Chart"}],
            "documents": [{"source": "ISOFAQ.pdf"}],
        },
    }
    ans, ctx, src = adapter._parse_response_body(raw_json_2)
    assert ans == "Take it to the HWAA."
    assert ctx == ["HWAA policy", "Waste Chart"]
    assert src == ["ISOFAQ.pdf"]


def test_compass_adapter_mock_fallback():
    adapter = CompassAgentRAGPipeline(mock_fallback=True)
    res = adapter.run("What tools are recommended for picking?")
    assert res.answer is not None
    assert len(res.retrieved_contexts) > 0


def test_compass_adapter_unconfigured_error():
    adapter = CompassAgentRAGPipeline(api_url="", mock_fallback=False)
    with pytest.raises(CompassAPIError, match="COMPASS_API_URL is not set"):
        adapter.run("test query")


@patch("requests.Session.post")
def test_compass_adapter_http_invocation(mock_post):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "answer": "Use a Mobile Warrior device.",
        "retrieval_context": ["Enterprise fulfillment tools documentation."],
        "source_ids": ["EnterpriseFulfillmentBestPractices.pdf"],
    }
    mock_post.return_value = mock_resp

    adapter = CompassAgentRAGPipeline(
        api_url="https://example.execute-api.us-east-1.amazonaws.com/prod/query",
        api_key="secret-api-key",
    )
    res = adapter.run("What tools are recommended for picking?")

    assert res.answer == "Use a Mobile Warrior device."
    assert res.source_ids == ["EnterpriseFulfillmentBestPractices.pdf"]
    assert mock_post.called
    headers = mock_post.call_args[1]["headers"]
    assert headers["x-api-key"] == "secret-api-key"
