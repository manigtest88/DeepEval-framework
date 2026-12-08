"""Factories for DeepEval's LLM-judged RAG metrics.

Exclusively uses Amazon Bedrock Claude 3.5 Sonnet v2 as the LLM-as-a-Judge.
"""

from __future__ import annotations

from functools import lru_cache

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)

try:  # DeepEval >= 4
    from deepeval.test_case import SingleTurnParams as TestCaseParams
except ImportError:  # DeepEval 3.x
    from deepeval.test_case import LLMTestCaseParams as TestCaseParams

from config.settings import Settings
from utils.logger import get_logger

log = get_logger("llm_metrics")


@lru_cache(maxsize=None)
def _bedrock_judge_model(model: str, region: str):
    """Return AmazonBedrockModel configured for Claude 3.5 Sonnet v2.

    Credentials resolve automatically via AWS standard provider chain:
    - AWS_ACCESS_KEY_ID & AWS_SECRET_ACCESS_KEY (& AWS_SESSION_TOKEN)
    - AWS_PROFILE
    - IAM Role / ECS / EKS / Instance metadata
    """
    from deepeval.models import AmazonBedrockModel

    log.info("Initializing Amazon Bedrock Judge Model: %s in region %s", model, region)
    return AmazonBedrockModel(
        model=model,
        region=region,
        cost_per_input_token=0.000003,
        cost_per_output_token=0.000015,
    )


def _common(settings: Settings, threshold: float) -> dict:
    return {
        "threshold": threshold,
        "model": _bedrock_judge_model(settings.eval_model, settings.aws_region),
        "strict_mode": settings.strict_mode,
        "async_mode": False,  # Sequential execution ensures readable logs and avoids Bedrock rate spikes
    }


def contextual_relevancy(settings: Settings, threshold: float):
    """Retrieval: is the retrieved context relevant to the user query?
    
    Required fields: input, retrieval_context.
    """
    return ContextualRelevancyMetric(
        include_reason=settings.include_reason,
        **_common(settings, threshold),
    )


def contextual_precision(settings: Settings, threshold: float):
    """Retrieval: are the most relevant context chunks ranked higher than irrelevant ones?
    
    Required fields: input, expected_output, retrieval_context.
    """
    return ContextualPrecisionMetric(
        include_reason=settings.include_reason,
        **_common(settings, threshold),
    )


def contextual_recall(settings: Settings, threshold: float):
    """Retrieval: does the retrieved context contain all facts present in expected_output?
    
    Required fields: input, expected_output, retrieval_context.
    """
    return ContextualRecallMetric(
        include_reason=settings.include_reason,
        **_common(settings, threshold),
    )


def faithfulness(settings: Settings, threshold: float):
    """Generation: is every factual claim in the answer grounded in the retrieved context?
    
    Detects hallucinations and unsupported statements.
    Required fields: input, actual_output, retrieval_context.
    """
    return FaithfulnessMetric(
        include_reason=settings.include_reason,
        **_common(settings, threshold),
    )


def answer_relevancy(settings: Settings, threshold: float):
    """Generation: does the answer directly address the user query without straying off topic?
    
    Required fields: input, actual_output.
    """
    return AnswerRelevancyMetric(
        include_reason=settings.include_reason,
        **_common(settings, threshold),
    )


def answer_correctness(settings: Settings, threshold: float):
    """End-to-end: does the answer factually match the expected ground-truth answer?
    
    Evaluated with Claude 3.5 Sonnet v2 using DeepEval's GEval rubric.
    Required fields: input, actual_output, expected_output.
    """
    return GEval(
        name="Answer Correctness",
        evaluation_steps=[
            "Check whether the facts in 'actual output' contradict any facts in 'expected output'.",
            "Heavily penalize omission of key operational details and required procedures present in 'expected output'.",
            "Extra supporting details are acceptable as long as they do not contradict 'expected output'.",
            "If 'expected output' states a specific department, procedure, tool, or document (e.g. ISOFAQ, HWAA, Mobile Warrior), verify it is accurately cited in 'actual output'.",
        ],
        evaluation_params=[
            TestCaseParams.INPUT,
            TestCaseParams.ACTUAL_OUTPUT,
            TestCaseParams.EXPECTED_OUTPUT,
        ],
        **_common(settings, threshold),
    )
