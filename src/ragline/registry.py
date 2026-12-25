"""A tiny plugin registry.

Components register under (kind, name)::

    @register("chunker", "recursive")
    class RecursiveChunker: ...

and the runtime builds them from config with ``create("chunker", "recursive", **params)``.
Third-party packages can register their own components on import, or via the
``ragline.plugins`` entry-point group (loaded lazily by :func:`load_plugins`).
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any, TypeVar

from .errors import NotFoundError

log = logging.getLogger("ragline.registry")
T = TypeVar("T")

_REGISTRY: dict[str, dict[str, Any]] = {}

# Modules that register built-in components. Imported lazily so that, e.g.,
# importing the chunkers never drags in torch.
_BUILTIN_MODULES = {
    "connector": ["ragline.connectors"],
    "parser": ["ragline.parsing"],
    "cleaner": ["ragline.cleaning"],
    "chunker": ["ragline.chunking"],
    "enricher": ["ragline.enrich"],
    "embedder": ["ragline.embedding"],
    "store": ["ragline.stores"],
    "reranker": ["ragline.retrieval.rerank"],
    "llm": ["ragline.generation.llm", "ragline.generation.claude_code"],
}
_plugins_loaded = False
_plugin_errors: dict[str, str] = {}


def register(kind: str, name: str) -> Callable[[T], T]:
    """Class decorator: make ``obj`` buildable as ``type: <name>`` for this stage.

    Registering a name that already exists replaces it (and logs a warning), so a
    plugin can deliberately override a built-in."""

    def deco(obj: T) -> T:
        existing = _REGISTRY.setdefault(kind, {}).get(name)
        if existing is not None and existing is not obj:
            log.warning(
                "%s %r is being replaced by %s.%s", kind, name, obj.__module__, getattr(obj, "__qualname__", obj)
            )
        _REGISTRY[kind][name] = obj
        return obj

    return deco


def load_plugins() -> None:
    global _plugins_loaded
    if _plugins_loaded:
        return
    _plugins_loaded = True
    for ep in entry_points(group="ragline.plugins"):
        try:
            ep.load()
        except Exception as e:  # one broken plugin must not hide the others or break core
            _plugin_errors[ep.name] = f"{type(e).__name__}: {e}"
            log.warning("ragline plugin %r failed to load: %s", ep.name, _plugin_errors[ep.name])


def _ensure(kind: str) -> None:
    for mod in _BUILTIN_MODULES.get(kind, []):
        importlib.import_module(mod)
    load_plugins()


def get(kind: str, name: str) -> Any:
    _ensure(kind)
    try:
        return _REGISTRY[kind][name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY.get(kind, {}))) or "(none)"
        broken = f" Plugins that failed to load: {', '.join(sorted(_plugin_errors))}." if _plugin_errors else ""
        raise NotFoundError(f"No {kind} named {name!r}. Known: {known}.{broken}") from None


def create(kind: str, name: str, /, **params: Any) -> Any:
    return get(kind, name)(**params)


def available(kind: str) -> list[str]:
    _ensure(kind)
    return sorted(_REGISTRY.get(kind, {}))
