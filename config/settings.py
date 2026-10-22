"""Central configuration: environment variables + thresholds.yaml."""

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


@dataclass
class Settings:
    eval_model: str
    eval_provider: str
    pipeline_path: str
    dataset_path: Path
    config_path: Path
    log_level: str
    reports_dir: Path
    include_reason: bool = True
    strict_mode: bool = False
    suites: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)

    def metric_config(self, suite: str, metric: str) -> dict[str, Any]:
        return self.suites.get(suite, {}).get(metric, {})

    @property
    def has_judge_credentials(self) -> bool:
        """True if an LLM judge is likely configured for EVAL_PROVIDER.

        For other providers configured via `deepeval set-...`, set
        EVAL_JUDGE_CONFIGURED=true.
        """
        if self.eval_provider == "bedrock":
            # AWS keys, a named profile, or any other boto3 credential source
            if os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("AWS_PROFILE"):
                return True
            try:
                import boto3
                return boto3.Session().get_credentials() is not None
            except Exception:
                return False
        return bool(os.getenv("OPENAI_API_KEY")) or os.getenv(
            "EVAL_JUDGE_CONFIGURED", ""
        ).lower() in ("1", "true", "yes")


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

    provider = (os.getenv("EVAL_PROVIDER") or judge.get("provider", "openai")).lower()
    if provider not in ("openai", "bedrock"):
        raise ValueError(f"EVAL_PROVIDER must be 'openai' or 'bedrock', got {provider!r}")

    return Settings(
        eval_provider=provider,
        eval_model=os.getenv("EVAL_MODEL") or judge.get("model", "gpt-4.1-mini"),
        pipeline_path=os.getenv("RAG_PIPELINE", "pipeline.mock_pipeline:MockRAGPipeline"),
        dataset_path=_resolve(os.getenv("EVAL_DATASET", "data/rag_test_cases.json")),
        config_path=config_file,
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        reports_dir=_resolve(os.getenv("EVAL_REPORTS_DIR", "reports")),
        include_reason=bool(judge.get("include_reason", True)),
        strict_mode=bool(judge.get("strict_mode", False)),
        suites=suites,
    )
