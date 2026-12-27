"""Local filesystem connector."""

from __future__ import annotations

import fnmatch
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

from ..interfaces import Connector
from ..registry import register
from ..types import RawDocument

# Extension -> MIME type for the formats the parsers understand. Anything else
# is passed through as octet-stream and the auto parser falls back to text.
MIME_BY_EXT: dict[str, str] = {
    ".pdf": "application/pdf",
    ".html": "text/html",
    ".htm": "text/html",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".json": "application/json",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


def guess_mime(name: str) -> str:
    """MIME type from a file name or URL path, by extension only.

    We deliberately avoid :mod:`mimetypes`: its answers depend on the OS
    registry (notably on Windows), which would make parsing non-reproducible.
    """
    return MIME_BY_EXT.get(PurePosixPath(name.split("?", 1)[0]).suffix.lower(), "application/octet-stream")


@register("connector", "local")
class LocalFolderConnector(Connector):
    """Yield every matching file under ``path`` (or ``path`` itself if it is a file).

    ``doc_id`` is the POSIX path relative to the root, so ids stay stable when
    the folder is moved or indexed from another OS.
    """

    def __init__(self, path: str, glob: str = "**/*", exclude: list[str] | None = None, name: str = "local") -> None:
        self.root = Path(path).expanduser()
        self.glob = glob
        self.exclude = list(exclude or [])
        self.name = name

    def _excluded(self, rel: str) -> bool:
        return any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(PurePosixPath(rel).name, pat) for pat in self.exclude)

    def _files(self) -> Iterator[tuple[Path, str]]:
        if not self.root.exists():
            raise FileNotFoundError(f"local connector: path does not exist: {self.root}")
        if self.root.is_file():
            yield self.root, self.root.name
            return
        for p in sorted(self.root.glob(self.glob)):
            if not p.is_file():
                continue
            rel = p.relative_to(self.root).as_posix()
            if not self._excluded(rel):
                yield p, rel

    def iter_documents(self) -> Iterator[RawDocument]:
        for path, rel in self._files():
            stat = path.stat()
            yield RawDocument(
                doc_id=rel,
                uri=path.resolve().as_uri(),
                data=path.read_bytes(),
                mime=guess_mime(path.name),
                metadata={
                    "source": self.name,
                    "path": rel,
                    "ext": path.suffix.lower().lstrip("."),
                    "mtime": stat.st_mtime,
                    "size": stat.st_size,
                },
            )
