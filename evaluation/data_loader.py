"""Load RAG test cases from JSON or CSV files."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from utils.logger import get_logger

log = get_logger("data_loader")

_LIST_FIELDS = ("expected_sources", "required_keywords", "tags", "retrieval_context", "source_ids")


def _split_list(value: Any) -> list[str]:
    """Split a string or list of values into a list of cleaned strings.
    
    Supports delimiters '|', ';', and ',' commonly used in CSV datasets.
    """
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        # Determine separator: prefer '|' if present, then ';', then ','
        sep = "|" if "|" in value else (";" if ";" in value else ("," if "," in value else None))
        if sep:
            return [v.strip() for v in value.split(sep) if v.strip()]
        return [value.strip()] if value.strip() else []
    return [str(value).strip()]


class DatasetError(ValueError):
    """Raised when a dataset file is missing or malformed."""


@dataclass
class RAGTestCase:
    id: str
    query: str
    expected_output: str | None = None          # ground-truth answer (optional)
    expected_sources: list[str] = field(default_factory=list)
    required_keywords: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    # Optional pre-recorded pipeline output (used by RecordedPipeline)
    actual_output: str | None = None
    retrieval_context: list[str] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], position: int) -> "RAGTestCase":
        # Normalize all keys to lowercase without extra spaces
        normalized = {str(k).strip().lower(): v for k, v in raw.items() if v is not None}
        
        query = str(normalized.get("query") or "").strip()
        if not query:
            raise DatasetError(f"Test case #{position} is missing a 'query' (or 'Query')")

        data: dict[str, Any] = {
            "id": str(normalized.get("id") or f"TC{position:03d}"),
            "query": query,
            "expected_output": normalized.get("expected_output") or None,
        }

        # Parse list fields
        for name in _LIST_FIELDS:
            data[name] = _split_list(normalized.get(name))

        # Optional single actual_output
        if "actual_output" in normalized and normalized["actual_output"]:
            data["actual_output"] = str(normalized["actual_output"])

        return cls(**data)


def load_test_cases(
    path: str | Path,
    tags: list[str] | None = None,
    limit: int | None = None,
) -> list[RAGTestCase]:
    """Load test cases from a .json or .csv file, optionally filtered by tag or limited in count."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"Dataset not found: {path}")

    suffix = path.suffix.lower()
    try:
        if suffix == ".json":
            with path.open(encoding="utf-8") as f:
                rows = json.load(f)
            if not isinstance(rows, list):
                raise DatasetError(f"{path.name}: top-level JSON must be a list of test cases")
        elif suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        else:
            raise DatasetError(f"Unsupported dataset format {suffix!r} (use .json or .csv)")
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{path.name}: invalid JSON - {exc}") from exc

    cases = [RAGTestCase.from_dict(row, i) for i, row in enumerate(rows, start=1)]

    ids = [c.id for c in cases]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise DatasetError(f"{path.name}: duplicate test case ids {sorted(duplicates)}")

    if tags:
        cases = [c for c in cases if set(tags) & set(c.tags)]

    if limit is not None and limit > 0:
        cases = cases[:limit]

    log.info("Loaded %d test case(s) from %s", len(cases), path.name)
    return cases
