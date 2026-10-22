"""Load RAG test cases from JSON or CSV files."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from utils.logger import get_logger

log = get_logger("data_loader")

# In CSV files, list fields hold multiple values separated by this character.
CSV_LIST_SEPARATOR = "|"
_LIST_FIELDS = ("expected_sources", "required_keywords", "tags", "retrieval_context", "source_ids")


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
        query = (raw.get("query") or "").strip()
        if not query:
            raise DatasetError(f"Test case #{position} is missing a 'query'")
        data = {k: raw.get(k) for k in cls.__dataclass_fields__ if raw.get(k) not in (None, "")}
        data["id"] = str(raw.get("id") or f"TC{position:03d}")
        data["query"] = query
        for name in _LIST_FIELDS:
            value = data.get(name, [])
            if isinstance(value, str):
                value = [v.strip() for v in value.split(CSV_LIST_SEPARATOR) if v.strip()]
            data[name] = list(value)
        return cls(**data)


def load_test_cases(path: str | Path, tags: list[str] | None = None) -> list[RAGTestCase]:
    """Load test cases from a .json or .csv file, optionally filtered by tag."""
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
            with path.open(encoding="utf-8", newline="") as f:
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

    log.info("Loaded %d test case(s) from %s", len(cases), path.name)
    return cases
