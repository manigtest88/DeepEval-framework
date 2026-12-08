"""Central configuration: environment variables + thresholds.yaml.

Configured exclusively for Amazon Bedrock Claude 3.5 Sonnet v2 as LLM-as-a-Judge.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env once, without overriding variables already set (e.g. by CI).
load_dotenv(PROJECT_ROOT / ".env", override=False)

SUITES = ("retrieval", "generation", "end_to_end")

DEFAULT_BEDROCK_MODEL = "us.anthropic.claude-sonnet-4-6"
DEFAULT_BEDROCK_REGION = "us-east-1"


@dataclass
class Settings:
    eval_model: str
    aws_region: str
    pipeline_path: str
    dataset_path: Path
    config_path: Path
    log_level: str
    reports_dir: Path
    include_reason: bool = True
    strict_mode: bool = False
    suites: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    eval_provider: str = "bedrock"
    agent_runtime_arn: str = ""
    agentcore_harness_arn: str = ""

    def metric_config(self, suite: str, metric: str) -> dict[str, Any]:
        return self.suites.get(suite, {}).get(metric, {})

    @property
    def has_judge_credentials(self) -> bool:
        """True if AWS Bedrock credentials can be resolved.

        Checks explicit AWS credentials (AWS_ACCESS_KEY_ID, AWS_PROFILE) or
        the standard boto3 credentials provider chain (IAM role, SSO, etc.).
        """
        if os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("AWS_PROFILE"):
            return True
        try:
            import boto3
            session = boto3.Session(region_name=self.aws_region)
            return session.get_credentials() is not None
        except Exception:
            return False


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_settings(config_path: str | None = None) -> Settings:
    config_file = _resolve(config_path or os.getenv("EVAL_CONFIG", "config/thresholds.yaml"))
    if not config_file.exists():
        raise FileNotFoundError(f"Threshold config not found: {config_file}")

    with config_file.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    judge = raw.get("judge", {})
    suites = raw.get("suites", {})
    unknown = set(suites) - set(SUITES)
    if unknown:
        raise ValueError(f"Unknown suite(s) in {config_file.name}: {sorted(unknown)}")

    for suite, metrics in suites.items():
        for name, cfg in (metrics or {}).items():
            threshold = cfg.get("threshold", 0.5)
            if not 0.0 <= float(threshold) <= 1.0:
                raise ValueError(f"{suite}.{name}: threshold must be in [0, 1], got {threshold}")

    aws_region = (
        os.getenv("AWS_REGION")
        or os.getenv("AWS_DEFAULT_REGION")
        or judge.get("region", DEFAULT_BEDROCK_REGION)
    )

    eval_model = (
        os.getenv("EVAL_MODEL")
        or os.getenv("BEDROCK_MODEL_ID")
        or judge.get("model", DEFAULT_BEDROCK_MODEL)
    )

    pipeline_path = os.getenv(
        "RAG_PIPELINE",
        "pipeline.agentcore_adapter:AgentCorePipeline",
    )

    dataset_path = _resolve(
        os.getenv("EVAL_DATASET", "data/compass_test_cases.csv")
    )

    return Settings(
        eval_model=eval_model,
        aws_region=aws_region,
        pipeline_path=pipeline_path,
        dataset_path=dataset_path,
        config_path=config_file,
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        reports_dir=_resolve(os.getenv("EVAL_REPORTS_DIR", "reports")),
        include_reason=bool(judge.get("include_reason", True)),
        strict_mode=bool(judge.get("strict_mode", False)),
        suites=suites,
        eval_provider="bedrock",
        agent_runtime_arn=os.getenv("AGENT_RUNTIME_ARN", ""),
        agentcore_harness_arn=os.getenv("AGENTCORE_HARNESS_ARN", ""),
    )
