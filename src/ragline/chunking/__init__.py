"""Chunkers: turn a ParsedDocument into retrievable Chunks.

Importing this package registers every built-in strategy under kind
``"chunker"``: ``fixed``, ``recursive``, ``structure`` and ``semantic``.
"""

from .fixed import FixedChunker
from .recursive import RecursiveChunker
from .semantic import SemanticChunker
from .structure import StructureChunker

__all__ = ["FixedChunker", "RecursiveChunker", "SemanticChunker", "StructureChunker"]
