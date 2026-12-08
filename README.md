# Compass Agent RAG & Amazon Bedrock AgentCore DeepEval Framework

A production-ready local evaluation framework for the **Compass AI Agent**, powered by **DeepEval** and evaluated with **Amazon Bedrock Claude** as the LLM-as-a-Judge.

This framework supports two integration modes:
1. **Amazon Bedrock AgentCore Runtime & Harness**: Direct AWS SDK (`boto3`) integration with live Bedrock AgentCore agents and Knowledge Bases.
2. **Amazon API Gateway Adapter**: HTTP REST / SigV4 integration with deployed RAG API endpoints.

---

## 1. System Architecture

The framework decouples the agent execution path (**Connection A**) from the evaluation judge path (**Connection B**):

```
                        ┌────────────────────────────────────────────────────────┐
                        │              CSV Golden Dataset                        │
                        │         (data/compass_test_cases.csv)                  │
                        │         - Query, Expected Output, Keywords, Sources    │
                        └───────────────────────────┬────────────────────────────┘
                                                    │
                                                    ▼
                        ┌────────────────────────────────────────────────────────┐
                        │      Evaluation Runner (evaluation/runner.py)          │
                        │      Or Pytest Suites (tests/rag/...)                  │
                        └───────────────────────────┬────────────────────────────┘
                                                    │
                                                    ▼
                        ┌────────────────────────────────────────────────────────┐
                        │           AgentCore Pipeline Adapter                   │
                        │         (pipeline/agentcore_adapter.py)                │
                        └───────────────────────────┬────────────────────────────┘
                                                    │
                                                    ▼
                        ┌────────────────────────────────────────────────────────┐
                        │           AgentCore Client (agentcore_client.py)       │
                        └───────────────────────────┬────────────────────────────┘
                                                    │
                       ====================== CONNECTION A ======================
                                                    │ boto3 bedrock-agentcore
                                                    │ invoke_harness / invoke_agent_runtime
                                                    ▼
                        ┌────────────────────────────────────────────────────────┐
                        │       Amazon Bedrock AgentCore Runtime / Harness       │
                        │       (e.g., cat_sbx_compass_tools_har-f4PiSujeg7)     │
                        │       - Executes deployed agent tools & Knowledge Base │
                        └───────────────────────────┬────────────────────────────┘
                                                    │
                                                    │ Streams Answer, Tool Chunks, Sources
                                                    ▼
                        ┌────────────────────────────────────────────────────────┐
                        │           DeepEval LLMTestCase Extraction              │
                        │           - input: User question                       │
                        │           - actual_output: Agent response text         │
                        │           - expected_output: Ground truth answer       │
                        │           - retrieval_context: KB text chunks          │
                        └───────────────────────────┬────────────────────────────┘
                                                    │
                       ====================== CONNECTION B ======================
                                                    │ boto3 bedrock-runtime
                                                    │ Converse API
                                                    ▼
                        ┌────────────────────────────────────────────────────────┐
                        │         Amazon Bedrock LLM-as-a-Judge                  │
                        │         Model: us.anthropic.claude-sonnet-4-6          │
                        │         (or us.anthropic.claude-3-5-sonnet-20241022)   │
                        └───────────────────────────┬────────────────────────────┘
                                                    │
                                                    ▼
                        ┌────────────────────────────────────────────────────────┐
                        │         Evaluation Metrics & Pass/Fail Reports         │
                        │         - G-Eval Answer Correctness                    │
                        │         - Answer Relevancy & Faithfulness              │
                        │         - Contextual Relevancy, Precision, Recall      │
                        │         - Deterministic: Keyword, Length, Latency      │
                        │         - Outputs: report.md, results.csv, results.json│
                        └────────────────────────────────────────────────────────┘
```

---

## 2. Metric Specifications

The framework evaluates 12 metrics across three suites:

| Suite | Metric | Judge / Type | Required Fields | Purpose / Evaluation Rubric |
|---|---|---|---|---|
| **Retrieval** | `contextual_relevancy` | Bedrock Claude | `input`, `retrieval_context` | Measures whether retrieved text chunks are relevant to the user query. |
| **Retrieval** | `contextual_precision` | Bedrock Claude | `input`, `expected_output`, `retrieval_context` | Verifies relevant context chunks are ranked higher than irrelevant ones. |
| **Retrieval** | `contextual_recall` | Bedrock Claude | `input`, `expected_output`, `retrieval_context` | Verifies retrieved contexts contain all facts needed to answer the question. |
| **Retrieval** | `context_retrieved` | Deterministic | `retrieval_context` | Confirms at least 1 context chunk was returned by the retriever. |
| **Retrieval** | `source_hit_rate` | Deterministic | `expected_sources`, `source_ids` | Verifies expected documents (e.g., `ISOFAQ.pdf`) are in `source_ids`. |
| **Generation** | `faithfulness` | Bedrock Claude | `input`, `actual_output`, `retrieval_context` | Detects hallucinations: verifies every claim in the answer is grounded in context. |
| **Generation** | `answer_relevancy` | Bedrock Claude | `input`, `actual_output` | Evaluates if the answer addresses the query directly without straying. |
| **Generation** | `answer_not_empty` | Deterministic | `actual_output` | Verifies response is non-empty and non-whitespace. |
| **Generation** | `keyword_coverage` | Deterministic | `actual_output`, `required_keywords` | Verifies presence of required procedural keywords / key phrases. |
| **Generation** | `answer_length` | Deterministic | `actual_output` | Asserts answer length is within threshold (default: ≤ 1500 chars). |
| **End-to-End**| `answer_correctness` | Bedrock Claude (GEval) | `input`, `actual_output`, `expected_output` | Evaluates factual correctness against golden answer using customized rubric. |
| **End-to-End**| `latency` | Deterministic | `latency_seconds` | Asserts total response latency meets threshold (default: ≤ 25s for live agent). |

---

## 3. Project Structure

```
DeepEval-framework/
├── agentcore_client.py           # Dedicated AgentCore SDK client (boto3 invoke_harness / invoke_agent_runtime)
├── adapters/                     # Backward-compatible adapter module aliases
├── config/
│   ├── settings.py               # Central configuration loaded from .env
│   └── thresholds.yaml           # Metric thresholds and model definitions
├── data/
│   ├── compass_test_cases.csv    # 10 Golden test cases with queries, expected outputs, keywords, sources
│   ├── knowledge_base.json       # Local documents for offline mock / fallback testing
│   ├── rag_test_cases.json       # Reference JSON dataset
│   ├── rag_test_cases.csv        # Reference CSV dataset
│   └── recorded_outputs.json     # Sample pre-recorded dataset for RecordedPipeline
├── pipeline/
│   ├── base.py                   # RAGPipeline interface & RAGResponse model
│   ├── agentcore_adapter.py      # Adapter invoking live AgentCore and returning RAGResponse
│   ├── compass_rag_adapter.py    # Direct / HTTP adapter for Custom Compass RAG Pipeline
│   ├── compass_adapter.py        # HTTP / SigV4 adapter for Amazon API Gateway
│   ├── custom_pipeline_template.py # Starter template for custom RAG pipeline adapters
│   ├── mock_pipeline.py          # Offline local mock pipeline
│   └── recorded_pipeline.py      # Offline replay pipeline
├── metrics/
│   ├── deterministic.py          # Rule-based custom DeepEval metrics (keywords, latency, length)
│   ├── llm_metrics.py            # Bedrock Claude judge metric factories (GEval, Relevancy, Faithfulness)
│   └── registry.py               # Metric registry & dependency resolution
├── evaluation/
│   ├── data_loader.py            # CSV & JSON loader with limit & filtering support
│   ├── test_case_builder.py      # Maps RAGResponse + RAGTestCase to LLMTestCase
│   ├── evaluator.py              # Resilient batch evaluation execution engine
│   ├── runner.py                 # CLI evaluation runner supporting suites, limits, and profiles
│   └── reporter.py               # Multi-format report generator (MD, JSON, CSV)
├── tests/
│   ├── test_agentcore_connection.py # Smoke test for AgentCore Runtime / Harness connectivity
│   ├── test_judge_model.py          # Smoke test for Bedrock Judge Model
│   ├── test_correctness.py          # Single-case DeepEval GEval evaluation test
│   ├── test_session_persistence.py  # Multi-turn conversational session persistence test
│   ├── test_compass_rag_adapter.py  # Smoke and unit tests for CustomCompassRAGAdapter
│   ├── unit/                        # Offline unit tests for adapters, framework, and metrics
│   └── rag/                         # Pytest test suites (retrieval, generation, e2e)
├── docs/                         # Architecture and incremental build guides
├── reports/                      # Timestamped evaluation reports (results.json, results.csv, report.md)
├── run_evaluation.py             # Entrypoint CLI script
├── evaluate_compass_rag.py       # Dedicated CLI runner for CustomCompassRAGAdapter
├── requirements.txt              # Python dependencies
├── pytest.ini                    # Pytest configuration
├── .env.example                  # Environment variables template
└── .env                          # Local environment variables & active credentials (git-ignored)
```

---

## 4. Configuration & Environment Setup

### 4.1 Prerequisites
- Python 3.10+
- AWS CLI installed and configured
- Active AWS credentials with permissions for:
  - `bedrock-agentcore:InvokeHarness` or `bedrock-agentcore:InvokeAgentRuntime`
  - `bedrock:InvokeModel` / `bedrock:Converse` for the judge model

### 4.2 Configure Environment (`.env`)
Copy the template and fill in your settings:
```bash
cp .env.example .env
```

Key environment variables:
```bash
# AWS Region & Active Profile / Credentials
AWS_REGION=us-east-1
# AWS_PROFILE=sandbox (or export AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN)

# Bedrock Judge Model (Connection B)
EVAL_MODEL=us.anthropic.claude-sonnet-4-6

# Bedrock AgentCore Settings (Connection A)
AGENT_RUNTIME_ARN=arn:aws:bedrock-agentcore:us-east-1:129898826326:runtime/harness_cat_sbx_compass_tools_har-urJ8pYBFnq
AGENTCORE_HARNESS_ARN=arn:aws:bedrock-agentcore:us-east-1:129898826326:harness/cat_sbx_compass_tools_har-f4PiSujeg7

# Active Evaluation Pipeline (Default: AgentCore Adapter)
RAG_PIPELINE=pipeline.agentcore_adapter:AgentCorePipeline
```

---

## 5. Verification & Smoke Tests

Before running a full evaluation suite, verify each connection independently:

### Step 1: Verify AgentCore Connectivity (Connection A)
Sends a test prompt to the deployed AgentCore Harness and verifies that the agent generates a response and retrieves knowledge base context:
```bash
python tests/test_agentcore_connection.py
```
*Expected Output:*
```text
AgentCore Invocation Successful!
Latency: 8.96s
Answer: Under the ISO 9001 standard, mandatory documents include...
Retrieved Contexts: 1 chunks
Source Documents: ['ISOFAQ.pdf']
```

### Step 2: Verify DeepEval Judge Model (Connection B)
Verifies that DeepEval can query Amazon Bedrock Claude via the Converse API:
```bash
python tests/test_judge_model.py
```
*Expected Output:*
```text
Bedrock Judge Model Successful!
Response: Model response confirmed.
```

### Step 3: Run Single Test Case Correctness Test
Invokes the live agent on test case `COM001` and evaluates factual correctness using DeepEval `GEval`:
```bash
python tests/test_correctness.py
```
*Expected Output:*
```text
Metric: answer_correctness | Score: 1.000 | Passed: True
Reason: The actual output directly aligns with the expected output...
```

### Step 4: Verify Multi-Turn Conversational Session Persistence
Verifies that `AgentCoreClient` preserves `runtimeSessionId` across consecutive conversational turns, and confirms that the deployed AgentCore agent recalls prior context:
```bash
python tests/test_session_persistence.py
```
*Expected Output:*
```text
[Session Started] ID: f611f9f6-0790-4e21-87dc-eac960928b18
[Turn 1] Prompt: My name is Alice and I am a quality auditor in the Dallas store.
[Turn 2] Prompt: What is my name, my role, and which store am I located at?
[Turn 2] Response: Based on the information you shared with me directly...
  - Name: {NAME}
  - Role: Quality Auditor
  - Store: Dallas store
Conversational Memory Verification: PASSED
```

---

## 6. Multi-Turn Session Management API

`AgentCoreClient` supports seamless multi-turn conversation evaluation by preserving `runtimeSessionId`:

```python
from agentcore_client import AgentCoreClient

client = AgentCoreClient()

# Method A: Using the session context manager
with client.session() as session_id:
    # Both turns will use the same AWS runtimeSessionId
    resp1 = client.invoke("I am an auditor for department 42.")
    resp2 = client.invoke("Which department do I audit?")
    print(resp2.answer)

# Method B: Explicit session control
client.start_session("custom-session-123")
resp1 = client.invoke("Turn 1 message")
resp2 = client.invoke("Turn 2 message")
client.reset_session()
```

---

## 7. Running Evaluations

### 7.1 Quick Smoke Evaluation (2 Test Cases)
Run a fast sanity check on the first 2 cases of the Golden Dataset across all suites:
```bash
python -m evaluation.runner --limit 2
```

### 7.2 Run RAG Groundedness & Faithfulness Suites
Evaluates hallucination detection (`faithfulness`) along with retrieval metrics (`contextual_precision`, `contextual_recall`, `contextual_relevancy`, and `source_hit_rate`):
```bash
python -m evaluation.runner --suite retrieval --suite generation
```

### 7.3 Run Specific Suites
```bash
# End-to-end suite only (Correctness + Latency)
python -m evaluation.runner --suite end_to_end

# Generation suite only (Faithfulness, Answer Relevancy, Keywords, Length)
python -m evaluation.runner --suite generation

# Retrieval suite only (Contextual Relevancy, Precision, Recall, Source Hit Rate)
python -m evaluation.runner --suite retrieval
```

### 7.4 Run Deterministic Checks Only (Fast & Free)
Evaluates rule-based metrics without invoking the LLM judge:
```bash
python -m evaluation.runner --no-llm
```

### 7.5 Run Full Golden Dataset Evaluation
Evaluates all 10 test cases in `data/compass_test_cases.csv`:
```bash
python -m evaluation.runner
```

### 7.6 Pytest Integration (CI/CD Gates)
```bash
# Run deterministic checks via pytest:
EVAL_NO_LLM=true pytest tests/rag

# Run end-to-end evaluation suite:
pytest tests/rag -m e2e
```

---

## 8. Reports & Evaluation Artifacts

Evaluation results are automatically written to a timestamped directory under `reports/YYYYMMDD_HHMMSS/` and mirrored to `reports/latest.*`:

1. **`report.md` (Executive Markdown Report)**:
   - Summary statistics (Total cases, Passed, Failed, Pass Rate %, Average Latency).
   - Per-suite breakdown with pass/fail counts.
   - Comprehensive Failure Log including test case IDs, user query, failed metrics, and exact LLM judge reasoning.

2. **`results.csv` (Tabular / Excel Report)**:
   - Detailed per-case and per-metric rows.
   - Columns: `test_case_id`, `suite`, `metric`, `score`, `threshold`, `passed`, `latency_seconds`, `query`, `expected_output`, `actual_output`, `reason`, `error`.

3. **`results.json` (Machine-Readable JSON)**:
   - Complete execution payload, including full retrieved context chunks, timestamps, and parameters for downstream ingestion.

---

## 9. Troubleshooting & FAQ

### Issue: `ValidationException: The agent runtime is managed by a harness...`
- **Cause**: Amazon Bedrock AgentCore distinguishes between standalone agent runtimes and harness-managed runtimes. Harness-managed runtimes must be invoked via `InvokeHarness` rather than `InvokeAgentRuntime`.
- **Solution**: Set `AGENTCORE_HARNESS_ARN` in `.env`. The `AgentCoreClient` automatically routes calls to `client.invoke_harness(harnessArn=...)`.

### Issue: `ExpiredTokenException` or `The security token included in the request is invalid`
- **Cause**: Temporary AWS STS / SSO credentials have expired.
- **Solution**: Refresh your AWS CLI credentials (e.g. `aws sso login`) and update `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_SESSION_TOKEN` in `.env`, or configure `AWS_PROFILE`.

### Issue: `latency` metric failures on live agent calls
- **Cause**: Live agents performing multi-step reasoning, tool execution, and vector search typically require 8–18 seconds. The default 10-second threshold may fail.
- **Solution**: Adjust `max_seconds: 25` in `config/thresholds.yaml` under `metrics.latency`.
