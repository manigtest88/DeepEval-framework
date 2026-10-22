# Build Guide: building this framework incrementally with Claude Code

This is the step-by-step plan used to build the framework. Use it to rebuild
the framework from scratch, to understand why each piece exists, or as a
template for extending it. **Don't start a step until the previous step's
validation passes.**

Each step lists: **Goal**, **Files**, **Prompt** for Claude Code, **Expected output**, **Validate**.

---

## Step 0: Environment

**Goal:** isolated Python environment with the minimum dependencies.
**Files:** `requirements.txt`, `.venv/`

**Prompt**
> Create a Python virtualenv in .venv and a requirements.txt containing only deepeval, python-dotenv, pyyaml and pytest. Install it and show me the installed deepeval version.

**Validate**
```bash
.venv/bin/python -c "import deepeval, dotenv, yaml, pytest; print(deepeval.__version__)"
```

---

## Step 1: Scaffold, configuration, logging

**Goal:** folder structure; secrets in env vars; thresholds in YAML; shared logger.
**Files:** `config/settings.py`, `config/thresholds.yaml`, `utils/logger.py`, `.env.example`, `.gitignore`, `pytest.ini`, empty `__init__.py` packages.

**Prompt**
> Create the folders config, data, evaluation, metrics, pipeline, reports, tests/unit, tests/rag, utils. Add config/thresholds.yaml with three suites (retrieval, generation, end_to_end); each metric has `enabled` and `threshold`. Add config/settings.py that loads .env with python-dotenv (without overriding real env vars), reads the YAML, validates that thresholds are between 0 and 1, and exposes a Settings dataclass (eval model, pipeline path, dataset path, reports dir, per-suite metric config). Add utils/logger.py with a console + rotating file logger. Add .env.example (no real secrets), .gitignore (ignore .env, .venv, reports output, logs) and pytest.ini with markers retrieval, generation, e2e.

**Expected output:** the files above. No secrets in any file.

**Validate**
```bash
python -c "from config.settings import load_settings; s=load_settings(); print(s.eval_model, list(s.suites))"
# → gpt-4.1-mini ['retrieval', 'generation', 'end_to_end']
```

---

## Step 2: Pipeline adapter interface

**Goal:** decouple the framework from *how* your RAG pipeline is built.
**Files:** `pipeline/base.py`, `pipeline/mock_pipeline.py`, `pipeline/recorded_pipeline.py`, `pipeline/custom_pipeline_template.py`, `data/knowledge_base.json`

**Prompt**
> In pipeline/base.py create a RAGResponse dataclass (answer, retrieved_contexts, optional source_ids and metadata) and an abstract RAGPipeline class with one method run(query) -> RAGResponse. Add load_pipeline("module:Class") that imports the class and checks that it subclasses RAGPipeline. Add a deterministic MockRAGPipeline (keyword-overlap retrieval over data/knowledge_base.json, extractive answer, no LLM), a RecordedPipeline that marks "use outputs stored in the dataset", and a commented template showing how to wrap an in-process function or an HTTP API. Create a small knowledge base of 6 fictional product docs.

**Expected output:** the mock pipeline answers sample questions and returns source ids.

**Validate**
```bash
python -c "from pipeline.base import load_pipeline; p=load_pipeline('pipeline.mock_pipeline:MockRAGPipeline'); print(p.run('How much storage does the Pro plan include?'))"
```

---

## Step 3: Test data and loader

**Goal:** test cases managed in JSON/CSV files, validated on load.
**Files:** `evaluation/data_loader.py`, `data/rag_test_cases.json`, `data/rag_test_cases.csv`, `data/recorded_outputs.json`

**Prompt**
> Create evaluation/data_loader.py with a RAGTestCase dataclass (id, query, optional expected_output, expected_sources, required_keywords, tags, and optional recorded actual_output/retrieval_context/source_ids) and load_test_cases(path, tags=None) supporting .json and .csv (list fields separated by '|' in CSV). Raise a clear DatasetError on a missing file, invalid JSON, missing query or duplicate ids. Create sample datasets: 7 JSON cases with expected outputs (include one out-of-scope question), 3 CSV cases, and 2 recorded cases where one answer is a deliberate hallucination.

**Validate**
```bash
python -c "from evaluation.data_loader import load_test_cases as l; print(len(l('data/rag_test_cases.json')), len(l('data/rag_test_cases.csv')))"
# → 7 3
```

---

## Step 4: Metrics (deterministic + LLM), grouped by suite

**Goal:** retrieval / generation / end-to-end metrics with configurable thresholds.
**Files:** `metrics/deterministic.py`, `metrics/llm_metrics.py`, `metrics/registry.py`

**Prompt**
> Create metrics/deterministic.py with a DeterministicMetric base class that subclasses deepeval's BaseMetric (implements measure, a_measure, is_successful, __name__) and these checks: ContextRetrieved, SourceHitRate, AnswerNotEmpty, KeywordCoverage, AnswerLength(max_chars), Latency(max_seconds). Extra inputs come from LLMTestCase.metadata. Create metrics/llm_metrics.py with factories for DeepEval's ContextualRelevancy, ContextualPrecision, ContextualRecall, Faithfulness, AnswerRelevancy, and an Answer Correctness GEval metric comparing actual_output with expected_output; the model name comes from settings. Create metrics/registry.py mapping each suite to MetricSpecs (key, kind, factory, required data) and a plan_metrics() function that returns the metrics to run plus the skipped ones with a reason (disabled / LLM off / missing data).

**Validate**
```bash
python -c "
from deepeval.test_case import LLMTestCase
from config.settings import load_settings
from metrics.registry import plan_metrics
tc = LLMTestCase(input='q', actual_output='a', retrieval_context=['c'])
run, skipped = plan_metrics('retrieval', tc, load_settings(), include_llm=False)
print([s.key for s,_ in run]); print([(s.key, s.reason) for s in skipped])"
```

---

## Step 5: Evaluator (batch runner + error handling)

**Goal:** run every case through pipeline → LLMTestCase → metrics; never crash on one bad case.
**Files:** `evaluation/test_case_builder.py`, `evaluation/evaluator.py`

**Prompt**
> Create evaluation/test_case_builder.py that converts a RAGTestCase + RAGResponse (+ latency) into a deepeval LLMTestCase, putting expected_sources, source_ids, required_keywords and latency in metadata. Create evaluation/evaluator.py with MetricResult, CaseResult and RunResult dataclasses (statuses PASS/FAIL/SKIPPED/ERROR, per-suite status, summary with per-suite and per-metric pass rates and average scores) and a RAGEvaluator that times the pipeline call, supports RecordedPipeline, creates fresh metric instances per case, and records pipeline or metric exceptions as ERROR, then continues.

**Validate:** covered by unit tests in Step 8 (`test_pipeline_error_is_recorded_not_raised`).

---

## Step 6: Reports

**Goal:** readable and machine-readable results.
**Files:** `evaluation/reporter.py`

**Prompt**
> Create evaluation/reporter.py that writes reports/<run_id>/results.json (full detail), results.csv (one row per case × metric) and report.md (summary tables by suite and metric, then failure details with judge reasons), copies the newest report to reports/latest.md and latest.json, and prints a compact console summary table.

---

## Step 7: CLI entry point

**Goal:** one command for batch runs, CI-friendly exit codes.
**Files:** `run_evaluation.py`

**Prompt**
> Create run_evaluation.py with argparse options --dataset, --pipeline, --config, --suite (repeatable), --tags, --no-llm and --output-dir. Fail fast with exit code 2 and a clear message on setup errors or when no judge API key is set (unless --no-llm). Exit 0 if every case passes, otherwise 1.

**Validate**
```bash
python run_evaluation.py --no-llm; echo "exit=$?"     # → table, all PASS, exit=0
python run_evaluation.py; echo "exit=$?"              # without key → clear error, exit=2
python run_evaluation.py --no-llm --pipeline pipeline.recorded_pipeline:RecordedPipeline \
  --dataset data/recorded_outputs.json; echo "exit=$?" # → REC002 FAIL, exit=1
ls reports/
```

---

## Step 8: Tests

**Goal:** framework self-tests plus pytest-style RAG evaluation using DeepEval `assert_test`.
**Files:** `tests/conftest.py`, `tests/unit/test_framework.py`, `tests/rag/test_retrieval.py`, `tests/rag/test_generation.py`, `tests/rag/test_end_to_end.py`

**Prompt**
> Add tests/conftest.py that parametrizes a `rag_case` fixture with every case from the configured dataset, caches pipeline output per case, and enables LLM metrics only when credentials exist and EVAL_NO_LLM isn't set. Add one test per suite in tests/rag that builds the suite's metrics and calls deepeval.assert_test. Add unit tests (no API key) for the loader (valid + invalid files), settings validation, each deterministic metric, the registry's skip logic, the evaluator's PASS/FAIL/ERROR handling, and report writing.

**Validate**
```bash
pytest -q          # → all tests pass without an API key
```

---

## Step 9: Docs and CI

**Files:** `README.md`, `.github/workflows/rag-eval.yml`, `reports/samples/`

**Prompt**
> Write a README covering architecture, data flow, structure, install, configuration, test data schema, running (CLI and pytest), connecting a real pipeline, extending with new metrics, CI/CD and troubleshooting. Add a GitHub Actions workflow that runs unit tests and deterministic checks on every push, runs the LLM evaluation only when the OPENAI_API_KEY secret exists, and publishes reports/latest.md to the job summary.

---

## Step 10: Turn on the LLM judge (needs your API key)

1. `cp .env.example .env` and set `OPENAI_API_KEY`.
2. `python run_evaluation.py --tags smoke`: a cheap first run (2 cases).
3. `python run_evaluation.py`: full run. Expect TC007 to fail Answer Relevancy / Correctness.
4. `python run_evaluation.py --pipeline pipeline.recorded_pipeline:RecordedPipeline --dataset data/recorded_outputs.json --suite generation`: expect REC002 to fail Faithfulness.
5. Tune thresholds in `config/thresholds.yaml` based on what you see.

## Step 11: Connect your real pipeline

> Copy pipeline/custom_pipeline_template.py to pipeline/my_pipeline.py and implement run() by calling <describe your pipeline: function / class / HTTP endpoint>. Map its answer, retrieved chunk texts and chunk ids into RAGResponse. Don't change my pipeline code. Then run the evaluation with --no-llm against it.

Then replace `data/rag_test_cases.json` with 10–20 real questions about your documents, with expected answers and expected source ids.
