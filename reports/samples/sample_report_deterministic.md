# RAG Evaluation Report - PASS

- **Run:** `20261001_110634`  |  **Pipeline:** `mock-keyword-rag`  |  **Dataset:** `rag_test_cases.json`
- **Judge model:** `none (deterministic only)`  |  **Duration:** 0.0s
- **Cases:** 7  |  PASS 7  |  FAIL 0  |  ERROR 0  |  **Pass rate:** 100%

## Results by suite

| Suite | PASS | FAIL | ERROR | SKIPPED |
|---|---|---|---|---|
| retrieval | 7 | 0 | 0 | 0 |
| generation | 7 | 0 | 0 | 0 |
| end_to_end | 7 | 0 | 0 | 0 |

## Results by metric

| Suite | Metric | Type | Threshold | Avg score | Pass rate | PASS | FAIL | ERROR | SKIPPED |
|---|---|---|---|---|---|---|---|---|---|
| retrieval | contextual_relevancy | llm | 0.50 | - | - | 0 | 0 | 0 | 7 |
| retrieval | contextual_precision | llm | 0.70 | - | - | 0 | 0 | 0 | 7 |
| retrieval | contextual_recall | llm | 0.70 | - | - | 0 | 0 | 0 | 7 |
| retrieval | context_retrieved | deterministic | 1.00 | 1.00 | 100% | 7 | 0 | 0 | 0 |
| retrieval | source_hit_rate | deterministic | 1.00 | 1.00 | 100% | 6 | 0 | 0 | 1 |
| generation | faithfulness | llm | 0.70 | - | - | 0 | 0 | 0 | 7 |
| generation | answer_relevancy | llm | 0.70 | - | - | 0 | 0 | 0 | 7 |
| generation | answer_not_empty | deterministic | 1.00 | 1.00 | 100% | 7 | 0 | 0 | 0 |
| generation | keyword_coverage | deterministic | 0.50 | 1.00 | 100% | 6 | 0 | 0 | 1 |
| generation | answer_length | deterministic | 1.00 | 1.00 | 100% | 7 | 0 | 0 | 0 |
| end_to_end | answer_correctness | llm | 0.60 | - | - | 0 | 0 | 0 | 7 |
| end_to_end | latency | deterministic | 1.00 | 1.00 | 100% | 7 | 0 | 0 | 0 |

## Failed / errored cases

None.
