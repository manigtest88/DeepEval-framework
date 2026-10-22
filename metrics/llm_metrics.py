"""Factories for DeepEval's LLM-judged RAG metrics."""

from __future__ import annotations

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

from functools import lru_cache

from config.settings import Settings


@lru_cache(maxsize=None)
def _judge_model(provider: str, model: str):
    """Return the judge for DeepEval: a model name (OpenAI) or a Bedrock model object."""
    if provider == "bedrock":
        import os

        from deepeval.models import AmazonBedrockModel

        # Credentials come from the standard AWS chain (env vars, profile, IAM role).
        return AmazonBedrockModel(model=model, region=os.getenv("AWS_REGION", "us-east-1"))
    return model or None  # None -> model configured via `deepeval set-...`


def _common(settings: Settings, threshold: float) -> dict:
    return {
        "threshold": threshold,
        "model": _judge_model(settings.eval_provider, settings.eval_model),
        "strict_mode": settings.strict_mode,
        "async_mode": False,  # sequential, easier to read logs and debug
    }


def contextual_relevancy(settings: Settings, threshold: float):
    """Retrieval: is the retrieved context relevant to the query?"""
    return ContextualRelevancyMetric(include_reason=settings.include_reason, **_common(settings, threshold))


def contextual_precision(settings: Settings, threshold: float):
    """Retrieval: are relevant chunks ranked above irrelevant ones? (needs expected_output)"""
    return ContextualPrecisionMetric(include_reason=settings.include_reason, **_common(settings, threshold))


def contextual_recall(settings: Settings, threshold: float):
    """Retrieval: does the context contain everything needed for the expected answer?"""
    return ContextualRecallMetric(include_reason=settings.include_reason, **_common(settings, threshold))


def faithfulness(settings: Settings, threshold: float):
    """Generation: is every claim in the answer supported by the retrieved context?"""
    return FaithfulnessMetric(include_reason=settings.include_reason, **_common(settings, threshold))


def answer_relevancy(settings: Settings, threshold: float):
    """Generation: does the answer address the query?"""
    return AnswerRelevancyMetric(include_reason=settings.include_reason, **_common(settings, threshold))


def answer_correctness(settings: Settings, threshold: float):
    """End-to-end: does the answer match the ground truth? (DeepEval has no
    built-in correctness metric, so we define one with GEval.)"""
    return GEval(
        name="Answer Correctness",
        evaluation_steps=[
            "Check whether the facts in 'actual output' contradict any facts in 'expected output'.",
            "Heavily penalize omission of key facts that are present in 'expected output'.",
            "Extra details are acceptable as long as they do not contradict 'expected output'.",
            "If 'expected output' says the information is unavailable, the 'actual output' should "
            "also decline rather than answer with unrelated information.",
        ],
        evaluation_params=[
            TestCaseParams.INPUT,
            TestCaseParams.ACTUAL_OUTPUT,
            TestCaseParams.EXPECTED_OUTPUT,
        ],
        **_common(settings, threshold),
    )
