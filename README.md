# RAG DeepEval Framework

A small, reusable framework for evaluating **RAG (Retrieval-Augmented Generation)** pipelines with [DeepEval](https://deepeval.com).

- Works with **any** RAG pipeline (LangChain, LlamaIndex, custom code, HTTP API) through one small adapter class.
- Evaluates **retrieval**, **generation** and **end-to-end** quality separately.
- Combines **deterministic** checks (free, fast, repeatable) with **LLM-judged** DeepEval metrics.
- Test data lives in **JSON/CSV**. Thresholds live in **YAML**. Secrets live in **environment variables**.
- Produces **JSON / CSV / Markdown** reports and CI-friendly exit codes.

---

## 1. Architecture

```
            ┌───────────────┐   query    ┌─────────────────────────┐
 data/*.json│  Data loader  │──────────▶│  Your RAG pipeline       │
 data/*.csv │ (RAGTestCase) │           │  (via RAGPipeline adapter)│
            └──────┬────────┘           └────────────┬────────────┘
                   │ expected_output,                │ answer, retrieved
                   │ expected_sources, keywords      │ contexts, source ids
                   ▼                                 ▼
            ┌──────────────────────────────────────────────┐
            │ Test case builder  →  deepeval LLMTestCase    │
            └──────────────────────┬───────────────────────┘
                                   ▼
     ┌──────────────── Metric registry (config/thresholds.yaml) ───────────────┐
     │  retrieval:   Contextual Relevancy/Precision/Recall | Context Retrieved, │
     │               Source Hit Rate                                            │
     │  generation:  Faithfulness, Answer Relevancy | Not Empty, Keywords, Length│
     │  end_to_end:  Answer Correctness (GEval)    | Latency                    │
     │               (LLM-judged)                    (deterministic)             │
     └──────────────────────────────┬───────────────────────────────────────────┘
                                    ▼
            ┌──────────────────────────────────────┐
            │ Evaluator: PASS / FAIL / SKIPPED /    │──▶ reports/<run_id>/results.json
            │ ERROR per metric, suite and case      │──▶ reports/<run_id>/results.csv
            └──────────────────────────────────────┘──▶ reports/<run_id>/report.md (+ latest.md)
```

**Data flow:** `Test Case → RAG Pipeline → Query + Context + Answer → DeepEval Metrics → Evaluation Results → PASS/FAIL Report`

### Key design decisions

| Decision | Why |
|---|---|
| One adapter interface (`RAGPipeline.run(query) -> RAGResponse`) | Your pipeline stays unchanged; the framework never imports LangChain/LlamaIndex. |
| Deterministic checks are DeepEval `BaseMetric` subclasses | They share one code path, one report and `assert_test` with LLM metrics. |
| Metrics declare what data they need | A case without `expected_output` *skips* Contextual Recall rather than failing it. |
| Errors are recorded, never fatal | A pipeline timeout on case 3 doesn't lose the results of cases 4–100. |
| Two entry points: CLI and pytest | CLI for batch runs/reports; pytest + `assert_test` for test-style CI gates. |

## 2. Project structure

```
├── config/
│   ├── settings.py            # loads .env + thresholds.yaml into a Settings object
│   └── thresholds.yaml        # per-metric enabled flag + threshold, grouped by suite
├── data/
│   ├── knowledge_base.json    # docs used by the mock pipeline
│   ├── rag_test_cases.json    # sample test cases (with expected outputs)
│   ├── rag_test_cases.csv     # same schema in CSV ('|' separates list values)
│   └── recorded_outputs.json  # pre-recorded pipeline outputs (offline mode)
├── pipeline/
│   ├── base.py                # RAGPipeline interface, RAGResponse, load_pipeline()
│   ├── mock_pipeline.py       # deterministic demo pipeline (no LLM)
│   ├── recorded_pipeline.py   # evaluate outputs stored in the dataset
│   └── custom_pipeline_template.py  # copy this to connect your pipeline
├── metrics/
│   ├── deterministic.py       # rule-based checks as DeepEval custom metrics
│   ├── llm_metrics.py         # DeepEval RAG metrics + GEval answer correctness
│   └── registry.py            # suite → metrics mapping, applicability rules
├── evaluation/
│   ├── data_loader.py         # JSON/CSV → RAGTestCase, validation
│   ├── test_case_builder.py   # RAGTestCase + RAGResponse → LLMTestCase
│   ├── evaluator.py           # batch runner, result models, error handling
│   └── reporter.py            # JSON / CSV / Markdown / console output
├── tests/
│   ├── unit/                  # framework self-tests (no API key needed)
│   └── rag/                   # retrieval / generation / end-to-end eval tests
├── utils/logger.py            # console + logs/evaluation.log
├── reports/samples/           # example report output
├── docs/BUILD_GUIDE.md        # step-by-step build log with Claude Code prompts
├── .github/workflows/rag-eval.yml  # example CI pipeline
├── .env.example  requirements.txt  pytest.ini  run_evaluation.py
```

## 3. Installation

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then edit .env
```

Minimum dependencies: `deepeval`, `python-dotenv`, `pyyaml`, `pytest`.

## 4. Configuration

### Secrets and environment (`.env`)

| Variable | Purpose | Default |
|---|---|---|
| `OPENAI_API_KEY` | Key for the LLM judge used by DeepEval metrics | – |
| `EVAL_MODEL` | Judge model name | `gpt-4.1-mini` |
| `RAG_PIPELINE` | Adapter class, `module.path:ClassName` | mock pipeline |
| `EVAL_DATASET` | Default test case file | `data/rag_test_cases.json` |
| `EVAL_CONFIG` | Threshold file | `config/thresholds.yaml` |
| `EVAL_REPORTS_DIR` | Report output folder | `reports` |
| `LOG_LEVEL` | `DEBUG` / `INFO` / `WARNING` / `ERROR` | `INFO` |
| `EVAL_NO_LLM` | `true` → pytest RAG tests run deterministic checks only | – |

`.env` is git-ignored. Real environment variables (e.g. CI secrets) take precedence over `.env`.

### Thresholds (`config/thresholds.yaml`)

```yaml
suites:
  generation:
    faithfulness:      {enabled: true, threshold: 0.7}
    keyword_coverage:  {enabled: true, threshold: 0.5}
  end_to_end:
    latency:           {enabled: true, threshold: 1.0, max_seconds: 10}
```

A metric **PASSES** when `score >= threshold`. A case passes when none of its metrics FAIL or ERROR. Use a different file per environment with `--config` or `EVAL_CONFIG`.

### Using AWS Bedrock as the judge

```bash
pip install boto3 aiobotocore    # Bedrock client libraries
```

In `.env`: `EVAL_PROVIDER=bedrock`, `AWS_REGION=...`, `EVAL_MODEL=<Bedrock model or inference-profile id>` (for example `us.anthropic.claude-sonnet-4-20250514-v1:0`). Credentials come from the standard AWS chain: `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`, `AWS_PROFILE`, or an IAM role. The model must be enabled for your account in the Bedrock console.

### Using a different judge model

DeepEval supports many providers. Configure one with its CLI, for example:

```bash
deepeval set-azure-openai --base-url=... --model=... --deployment-name=... --api-version=...
deepeval set-ollama --model=llama3.1
```

Then leave `EVAL_MODEL` empty in `.env` (so the DeepEval-configured model is used) and set `EVAL_JUDGE_CONFIGURED=true`, because the framework only checks for `OPENAI_API_KEY` by default.

## 5. Test data

Each test case (JSON object or CSV row):

| Field | Required | Used by |
|---|---|---|
| `id` | recommended | reports |
| `query` | **yes** | everything |
| `expected_output` | optional | Contextual Precision, Contextual Recall, Answer Correctness |
| `expected_sources` | optional | Source Hit Rate |
| `required_keywords` | optional | Keyword Coverage |
| `tags` | optional | `--tags` filter |
| `actual_output`, `retrieval_context`, `source_ids` | only in recorded mode | RecordedPipeline |

In CSV, list fields use `|` as separator: `authenticator|hardware`.

Metrics whose data is missing are reported as **SKIPPED** rather than FAIL.

## 6. Running

### CLI (batch evaluation + reports)

```bash
python run_evaluation.py --no-llm                        # deterministic only, no API key, free
python run_evaluation.py                                 # all suites, all metrics
python run_evaluation.py --suite retrieval               # one suite (repeatable)
python run_evaluation.py --dataset data/rag_test_cases.csv --tags smoke
python run_evaluation.py --pipeline pipeline.recorded_pipeline:RecordedPipeline \
                         --dataset data/recorded_outputs.json
```

| Exit code | Meaning |
|---|---|
| 0 | all cases passed |
| 1 | at least one case FAILED or ERRORED |
| 2 | setup problem (missing key, bad config, dataset not found…) |

Outputs: `reports/<run_id>/results.json` (full detail incl. judge reasons), `results.csv` (one row per metric, Excel-friendly), `report.md` (summary + failure details), plus `reports/latest.md|json`. Logs go to `logs/evaluation.log`. See `reports/samples/` for examples.

### pytest (test-style gates using DeepEval `assert_test`)

```bash
pytest tests/unit                    # framework self-tests, no API key
pytest tests/rag                     # every dataset case × 3 suites
pytest tests/rag -m retrieval        # only retrieval tests (markers: retrieval, generation, e2e)
EVAL_NO_LLM=true pytest tests/rag    # deterministic checks only
deepeval test run tests/rag          # same tests via DeepEval's runner (nicer output)
```

Without an API key, `tests/rag` runs only the deterministic metrics.

### What to expect with the mock pipeline

The mock pipeline is deliberately imperfect. With `--no-llm` all cases pass, but with the LLM judge you should see failures. For example, **TC007** (student discount, which isn't in the docs) gets a refund-policy answer. That passes every rule-based check, but Answer Relevancy and Answer Correctness should catch it. In recorded mode, **REC002** is a hallucination ("10 TB cap"), which Faithfulness should flag. This shows why both kinds of checks are useful.

The CSV dataset shows why the suites are kept separate. For **CSV002** and **CSV003**, *retrieval PASSES* because the right document was fetched, but *generation FAILS* on keyword coverage because the answer picked the wrong sentences. The bug is in the generator, not the retriever.

## 7. Connecting your real RAG pipeline

1. `cp pipeline/custom_pipeline_template.py pipeline/my_pipeline.py`
2. Implement `run()`: call your existing code and map the result:

```python
class MyRAGPipeline(RAGPipeline):
    name = "support-bot-v2"

    def run(self, query: str) -> RAGResponse:
        result = my_app.answer_question(query)          # your existing code
        return RAGResponse(
            answer=result["answer"],
            retrieved_contexts=[d.text for d in result["docs"]],
            source_ids=[d.id for d in result["docs"]],  # optional
        )
```

3. Set `RAG_PIPELINE=pipeline.my_pipeline:MyRAGPipeline` in `.env` (or use `--pipeline`).
4. Replace the sample data in `data/` with questions about *your* documents.

Can't call the pipeline from Python? Export query/answer/contexts to JSON and use `RecordedPipeline`.

## 8. Extending

**Add a deterministic metric**: subclass `DeterministicMetric` in `metrics/deterministic.py`:

```python
class NoPIIMetric(DeterministicMetric):
    metric_name = "No PII"
    def _evaluate(self, test_case):
        found = re.findall(r"\b\d{3}-\d{2}-\d{4}\b", test_case.actual_output or "")
        return (0.0, f"PII found: {found}") if found else (1.0, "No PII found.")
```

Register it in `metrics/registry.py` → `SUITE_METRICS["generation"]` with `MetricSpec("no_pii", DETERMINISTIC, _det(NoPIIMetric))`, then add `no_pii: {enabled: true, threshold: 1.0}` to `thresholds.yaml`.

**Add an LLM metric**: add a factory in `metrics/llm_metrics.py` (any DeepEval metric or a custom `GEval` with your own criteria), then register it and configure it the same way.

**Add a suite**: add a key to `SUITE_METRICS`, `SUITES` in `config/settings.py`, and `thresholds.yaml`.

## 9. CI/CD

`.github/workflows/rag-eval.yml` is an example GitHub Actions workflow. It runs the unit tests and deterministic checks on every push, runs the LLM evaluation when the `OPENAI_API_KEY` secret is set, publishes `reports/latest.md` to the job summary and uploads `reports/` as an artifact. Other CI systems only need: `pip install -r requirements.txt`, `python run_evaluation.py`, and the exit code.

Tips: LLM-judged scores vary a little between runs. Leave some margin in thresholds, pin `EVAL_MODEL`, and gate merges on a smoke subset (`--tags smoke`) when cost matters.

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `No LLM judge credentials found` (exit 2) | Set `OPENAI_API_KEY` in `.env`, or use `--no-llm` |
| Metric status `ERROR` with `401` | API key invalid/expired |
| Everything `SKIPPED` for a metric | The test cases lack its required data (see section 5) |
| `Pipeline must return RAGResponse` | Your adapter's `run()` returns the wrong type |
| Need more detail | `LOG_LEVEL=DEBUG`; check `logs/evaluation.log` and `results.json` reasons |
