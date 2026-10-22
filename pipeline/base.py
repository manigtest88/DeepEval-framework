"""The only contract between your RAG pipeline and this framework.

To connect a real pipeline, subclass `RAGPipeline` and implement `run()`.
Nothing else in the framework needs to know how your pipeline works
(LangChain, LlamaIndex, raw HTTP API, ...).
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RAGResponse:
    """What a pipeline returns for one query."""

    answer: str
    retrieved_contexts: list[str]
    # Optional IDs of retrieved documents/chunks, used by deterministic retrieval checks.
    source_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class RAGPipeline(ABC):
    """Adapter interface. Implement `run` to wrap your existing pipeline."""

    name: str = "rag-pipeline"

    @abstractmethod
    def run(self, query: str) -> RAGResponse:
        """Answer `query` and return the answer plus the retrieved context."""


def load_pipeline(dotted_path: str, **kwargs: Any) -> RAGPipeline:
    """Load a pipeline from "package.module:ClassName"."""
    if ":" not in dotted_path:
        raise ValueError(f"Pipeline path must look like 'module.path:ClassName', got {dotted_path!r}")
    module_name, class_name = dotted_path.split(":", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name, None)
    if cls is None:
        raise ImportError(f"Class {class_name!r} not found in module {module_name!r}")
    if not (isinstance(cls, type) and issubclass(cls, RAGPipeline)):
        raise TypeError(f"{dotted_path} must be a subclass of RAGPipeline")
    return cls(**kwargs)
