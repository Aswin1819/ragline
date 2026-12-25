"""Ragline: a declarative, incremental, measurable RAG pipeline engine."""

from .config import PipelineConfig, load_config
from .types import Answer, Chunk, ParsedDocument, RawDocument, ScoredChunk

__version__ = "0.1.0"


def __getattr__(name: str):  # lazy: importing ragline must stay cheap
    if name == "Pipeline":
        from .runtime.pipeline import Pipeline

        return Pipeline
    raise AttributeError(name)


__all__ = [
    "Pipeline",
    "PipelineConfig",
    "load_config",
    "Answer",
    "Chunk",
    "ParsedDocument",
    "RawDocument",
    "ScoredChunk",
    "__version__",
]
