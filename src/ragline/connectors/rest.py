"""Generic JSON REST API connector with page- or cursor-based pagination."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx

from ..errors import ConfigError
from ..interfaces import Connector
from ..registry import register
from ..types import RawDocument


def _dig(obj: Any, path: str) -> Any:
    """Follow a dotted path (``"data.items"``) through nested dicts; ``""`` is the object itself."""
    for part in filter(None, path.split(".")):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(part)
    return obj


@register("connector", "rest")
class RestConnector(Connector):
    """GET a JSON API and yield one document per item.

    ``pagination`` selects how to walk pages:

    * ``None`` - a single request.
    * ``{"type": "page", "param": "page", "start": 1, "size_param": "per_page", "size": 100}``
      - increments a page number until a page returns no items.
    * ``{"type": "cursor", "param": "cursor", "cursor_path": "next_cursor"}``
      - passes the cursor found at ``cursor_path`` in each response until it is empty.

    Auth headers are given by *naming environment variables*
    (``headers_env={"Authorization": "MY_API_TOKEN"}``) so secrets never land
    in config files. ``transport`` lets tests use ``httpx.MockTransport``.
    """

    def __init__(
        self,
        url: str,
        items_path: str = "items",
        id_field: str = "id",
        text_fields: list[str] | None = None,
        headers_env: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        pagination: dict[str, Any] | None = None,
        max_pages: int = 20,
        name: str = "rest",
        timeout: float = 30,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.url = url
        self.items_path = items_path
        self.id_field = id_field
        self.text_fields = list(text_fields) if text_fields is not None else ["title", "body"]
        self.headers_env = dict(headers_env or {})
        self.params = dict(params or {})
        self.pagination = dict(pagination or {})
        self.max_pages = max_pages
        self.name = name
        self.timeout = timeout
        self._transport = transport
        kind = self.pagination.get("type")
        if kind not in (None, "page", "cursor"):
            raise ValueError(f"rest connector: unknown pagination type {kind!r}")

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        for header, env_var in self.headers_env.items():
            value = os.environ.get(env_var)
            if value is None:
                raise ConfigError(
                    f"rest connector: environment variable {env_var!r} (for header {header!r}) is not set"
                )
            headers[header] = value
        return headers

    def _pages(self, client: httpx.Client) -> Iterator[list[Any]]:
        kind = self.pagination.get("type")
        params = dict(self.params)
        page_param = self.pagination.get("param", "page" if kind == "page" else "cursor")
        if kind == "page":
            params[page_param] = self.pagination.get("start", 1)
            if self.pagination.get("size_param") and self.pagination.get("size"):
                params[self.pagination["size_param"]] = self.pagination["size"]
        for _ in range(self.max_pages):
            resp = client.get(self.url, params=params)
            resp.raise_for_status()
            try:
                payload = resp.json()
            except json.JSONDecodeError as e:
                raise ValueError(f"rest connector: {resp.url} did not return JSON") from e
            items = _dig(payload, self.items_path)
            if items is None:
                items = []
            if not isinstance(items, list):
                raise TypeError(f"rest connector: {self.items_path!r} is not a list in the response")
            yield items
            if kind == "page":
                if not items:
                    return
                params[page_param] += 1
            elif kind == "cursor":
                cursor = _dig(payload, self.pagination.get("cursor_path", "next_cursor"))
                if not cursor or not items:
                    return
                params[page_param] = cursor
            else:
                return

    def iter_documents(self) -> Iterator[RawDocument]:
        with httpx.Client(timeout=self.timeout, headers=self._headers(), transport=self._transport) as client:
            for items in self._pages(client):
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    item_id = _dig(item, self.id_field)
                    if item_id is None:
                        raise ValueError(f"rest connector: item without {self.id_field!r}: {item!r:.200}")
                    parts = [str(_dig(item, f)).strip() for f in self.text_fields if _dig(item, f) not in (None, "")]
                    meta = {
                        k: v
                        for k, v in item.items()
                        if k not in self.text_fields and isinstance(v, (str, int, float, bool))
                    }
                    meta["source"] = self.name
                    yield RawDocument(
                        doc_id=str(item_id),
                        uri=f"{self.url}#{item_id}",
                        data="\n\n".join(parts).encode("utf-8"),
                        mime="text/plain",
                        metadata=meta,
                    )
