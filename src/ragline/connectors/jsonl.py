"""JSON-Lines connector (BEIR ``corpus.jsonl`` and similar dumps)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from ..interfaces import Connector
from ..registry import register
from ..types import RawDocument


@register("connector", "jsonl")
class JsonlConnector(Connector):
    """One :class:`RawDocument` per line of a ``.jsonl`` file.

    The defaults match the BEIR corpus format ``{"_id", "title", "text",
    "metadata"}``, which is how the benchmark harness ingests its corpora.
    The text fields are joined with blank lines so a title becomes its own
    paragraph for the chunker. ``ids`` restricts ingestion to a subset (e.g.
    the documents judged in a sampled qrels file); ``limit`` caps the number
    of documents yielded.
    """

    def __init__(
        self,
        path: str,
        id_field: str = "_id",
        text_fields: list[str] | None = None,
        metadata_fields: list[str] | None = None,
        name: str = "jsonl",
        limit: int | None = None,
        ids: Iterable[str] | None = None,
    ) -> None:
        self.path = Path(path).expanduser()
        self.id_field = id_field
        self.text_fields = list(text_fields) if text_fields is not None else ["title", "text"]
        self.metadata_fields = list(metadata_fields or [])
        self.name = name
        self.limit = limit
        self.ids = {str(i) for i in ids} if ids is not None else None

    def iter_documents(self) -> Iterator[RawDocument]:
        if not self.path.is_file():
            raise FileNotFoundError(f"jsonl connector: file not found: {self.path}")
        uri_base = self.path.resolve().as_uri()
        emitted = 0
        with self.path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                if self.limit is not None and emitted >= self.limit:
                    return
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{self.path}:{lineno}: invalid JSON: {e}") from e
                if not isinstance(rec, dict) or self.id_field not in rec:
                    raise ValueError(f"{self.path}:{lineno}: missing id field {self.id_field!r}")
                doc_id = str(rec[self.id_field])
                if self.ids is not None and doc_id not in self.ids:
                    continue
                yield self._to_raw(rec, doc_id, f"{uri_base}#{doc_id}")
                emitted += 1

    def _to_raw(self, rec: dict[str, Any], doc_id: str, uri: str) -> RawDocument:
        parts = [str(rec[f]).strip() for f in self.text_fields if rec.get(f)]
        text = "\n\n".join(p for p in parts if p)
        metadata: dict[str, Any] = {"source": self.name}
        if isinstance(rec.get("metadata"), dict):
            metadata.update(rec["metadata"])
        if rec.get("title"):
            metadata["title"] = str(rec["title"])
        for f in self.metadata_fields:
            if f in rec:
                metadata[f] = rec[f]
        return RawDocument(doc_id=doc_id, uri=uri, data=text.encode("utf-8"), mime="text/plain", metadata=metadata)
