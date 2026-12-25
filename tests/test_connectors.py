"""Connector tests: local files, JSONL, and HTTP/S3 sources with mocked transports."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pytest

from ragline.connectors import JsonlConnector, LocalFolderConnector, RestConnector, S3Connector, WebConnector
from ragline.errors import ConfigError
from ragline.registry import available, create


def test_all_connectors_registered() -> None:
    assert {"local", "jsonl", "web", "s3", "rest"} <= set(available("connector"))
    assert isinstance(create("connector", "jsonl", path="corpus.jsonl"), JsonlConnector)


# --- local -----------------------------------------------------------------------------
def test_local_folder(tmp_path: Path) -> None:
    (tmp_path / "docs" / "sub").mkdir(parents=True)
    (tmp_path / "docs" / "a.md").write_text("# A", encoding="utf-8")
    (tmp_path / "docs" / "sub" / "b.HTML").write_text("<p>b</p>", encoding="utf-8")
    (tmp_path / "docs" / "sub" / "skip.tmp").write_text("x", encoding="utf-8")

    conn = LocalFolderConnector(str(tmp_path / "docs"), exclude=["*.tmp"], name="kb")
    docs = {d.doc_id: d for d in conn.iter_documents()}

    assert set(docs) == {"a.md", "sub/b.HTML"}
    b = docs["sub/b.HTML"]
    assert b.mime == "text/html"
    assert b.uri.startswith("file://")
    assert b.data == b"<p>b</p>"
    assert b.metadata["source"] == "kb" and b.metadata["path"] == "sub/b.HTML"
    assert b.metadata["ext"] == "html" and b.metadata["size"] == 8 and b.metadata["mtime"] > 0
    assert docs["a.md"].mime == "text/markdown"
    assert conn.name == "kb"


def test_local_single_file_and_missing(tmp_path: Path) -> None:
    f = tmp_path / "report.pdf"
    f.write_bytes(b"%PDF-1.4")
    (doc,) = LocalFolderConnector(str(f)).iter_documents()
    assert doc.doc_id == "report.pdf" and doc.mime == "application/pdf"
    with pytest.raises(FileNotFoundError):
        list(LocalFolderConnector(str(tmp_path / "nope")).iter_documents())


# --- jsonl -----------------------------------------------------------------------------
def _write_corpus(path: Path) -> None:
    rows = [
        {"_id": "d1", "title": "Aspirin", "text": "Aspirin reduces fever.", "metadata": {"year": 2001}},
        {"_id": "d2", "title": "", "text": "Ibuprofen is an NSAID.", "lang": "en"},
        {"_id": 3, "title": "Paracetamol", "text": "Also called acetaminophen."},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")


def test_jsonl_beir_format(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    _write_corpus(corpus)
    docs = list(JsonlConnector(str(corpus), metadata_fields=["lang"]).iter_documents())

    assert [d.doc_id for d in docs] == ["d1", "d2", "3"]
    assert docs[0].data.decode() == "Aspirin\n\nAspirin reduces fever."
    assert docs[0].mime == "text/plain"
    assert docs[0].metadata == {"source": "jsonl", "year": 2001, "title": "Aspirin"}
    assert docs[1].data.decode() == "Ibuprofen is an NSAID."  # empty title skipped
    assert docs[1].metadata["lang"] == "en"
    assert docs[0].uri.endswith("#d1")


def test_jsonl_ids_and_limit(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    _write_corpus(corpus)
    assert [d.doc_id for d in JsonlConnector(str(corpus), ids=["3", "d1"]).iter_documents()] == ["d1", "3"]
    assert [d.doc_id for d in JsonlConnector(str(corpus), limit=2).iter_documents()] == ["d1", "d2"]


def test_jsonl_bad_line_reports_location(tmp_path: Path) -> None:
    corpus = tmp_path / "bad.jsonl"
    corpus.write_text('{"_id": "ok", "text": "x"}\n{not json}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        list(JsonlConnector(str(corpus)).iter_documents())


# --- web -------------------------------------------------------------------------------
SITE = {
    "/robots.txt": ("text/plain", "User-agent: *\nDisallow: /private\n"),
    "/sitemap.xml": (
        "application/xml",
        (
            '<?xml version="1.0"?><sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            "<sitemap><loc>https://ex.com/sm-pages.xml</loc></sitemap></sitemapindex>"
        ),
    ),
    "/sm-pages.xml": (
        "application/xml",
        (
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            "<url><loc>https://ex.com/a</loc></url><url><loc>https://ex.com/private/x</loc></url>"
            "</urlset>"
        ),
    ),
    "/a": ("text/html", '<a href="/b#frag">b</a><a href="https://other.com/z">z</a><a href="/private/y">p</a>'),
    "/b": ("text/html; charset=utf-8", '<a href="/c">c</a>'),
    "/c": ("text/html", "deep"),
}


def site_transport(log: list[str]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        log.append(str(request.url))
        if request.url.host != "ex.com" or request.url.path not in SITE:
            return httpx.Response(404)
        ctype, body = SITE[request.url.path]
        return httpx.Response(200, headers={"content-type": ctype}, text=body)

    return httpx.MockTransport(handler)


def test_web_sitemap_index_robots_and_crawl() -> None:
    log: list[str] = []
    conn = WebConnector(sitemap="https://ex.com/sitemap.xml", crawl_depth=1, delay=0, transport=site_transport(log))
    docs = list(conn.iter_documents())

    assert [d.doc_id for d in docs] == ["https://ex.com/a", "https://ex.com/b"]  # depth 1 stops before /c
    assert docs[1].mime == "text/html"
    assert docs[0].metadata["source"] == "web"
    assert not any("/private" in u for u in log if "robots" not in u)  # disallowed never fetched
    assert not any("other.com" in u for u in log)  # same_domain


def test_web_max_pages_and_failures() -> None:
    log: list[str] = []
    conn = WebConnector(
        urls=["https://ex.com/missing", "https://ex.com/a", "https://ex.com/b"],
        max_pages=1,
        delay=0,
        transport=site_transport(log),
    )
    docs = list(conn.iter_documents())
    assert [d.doc_id for d in docs] == ["https://ex.com/a"]  # 404 skipped, then capped


def test_web_requires_a_source() -> None:
    with pytest.raises(ValueError):
        WebConnector()


# --- rest ------------------------------------------------------------------------------
def test_rest_page_pagination_with_env_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_API_TOKEN", "Bearer s3cret")
    seen_auth: list[str | None] = []
    pages = {
        "1": [{"id": 1, "title": "One", "body": "first", "status": "open"}],
        "2": [{"id": 2, "title": "Two", "body": "second", "status": "closed"}],
        "3": [],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("Authorization"))
        assert request.url.params["state"] == "all"
        return httpx.Response(200, json={"data": {"items": pages[request.url.params["page"]]}})

    conn = RestConnector(
        "https://api.ex.com/issues",
        items_path="data.items",
        headers_env={"Authorization": "TEST_API_TOKEN"},
        params={"state": "all"},
        pagination={"type": "page"},
        transport=httpx.MockTransport(handler),
    )
    docs = list(conn.iter_documents())
    assert [d.doc_id for d in docs] == ["1", "2"]
    assert docs[0].data.decode() == "One\n\nfirst"
    assert docs[1].metadata == {"id": 2, "status": "closed", "source": "rest"}
    assert seen_auth == ["Bearer s3cret"] * 3


def test_rest_cursor_pagination() -> None:
    responses = {
        None: {"items": [{"id": "a", "title": "A"}], "next": "c2"},
        "c2": {"items": [{"id": "b", "title": "B"}], "next": None},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses[request.url.params.get("after")])

    conn = RestConnector(
        "https://api.ex.com/x",
        text_fields=["title"],
        pagination={"type": "cursor", "param": "after", "cursor_path": "next"},
        transport=httpx.MockTransport(handler),
    )
    assert [d.doc_id for d in conn.iter_documents()] == ["a", "b"]


def test_rest_missing_env_var_is_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOPE_TOKEN", raising=False)
    conn = RestConnector(
        "https://api.ex.com/x",
        headers_env={"Authorization": "NOPE_TOKEN"},
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})),
    )
    with pytest.raises(ConfigError, match="NOPE_TOKEN"):
        list(conn.iter_documents())


def test_rest_max_pages_bounds_runaway_pagination() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": [{"id": request.url.params["page"]}]})

    conn = RestConnector(
        "https://api.ex.com/x", pagination={"type": "page"}, max_pages=3, transport=httpx.MockTransport(handler)
    )
    assert len(list(conn.iter_documents())) == 3


# --- s3 --------------------------------------------------------------------------------
class FakeS3:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects
        self.calls: list[dict] = []

    def get_paginator(self, op: str):
        assert op == "list_objects_v2"
        fake = self

        class Paginator:
            def paginate(self, Bucket: str, Prefix: str):
                fake.calls.append({"Bucket": Bucket, "Prefix": Prefix})
                keys = sorted(k for k in fake.objects if k.startswith(Prefix))
                for i in range(0, len(keys), 2):  # two keys per page to exercise paging
                    yield {
                        "Contents": [{"Key": k, "Size": len(fake.objects[k]), "ETag": '"e"'} for k in keys[i : i + 2]]
                    }

        return Paginator()

    def get_object(self, Bucket: str, Key: str) -> dict:
        return {"Body": io.BytesIO(self.objects[Key]), "ContentType": "text/plain"}


def test_s3_with_fake_client() -> None:
    client = FakeS3({"kb/a.pdf": b"%PDF", "kb/dir/": b"", "kb/b.md": b"# b", "kb/c": b"c", "other/x": b"x"})
    conn = S3Connector("bucket", prefix="kb/", client=client)
    docs = list(conn.iter_documents())
    assert [d.doc_id for d in docs] == ["kb/a.pdf", "kb/b.md", "kb/c"]
    assert [d.mime for d in docs] == ["application/pdf", "text/markdown", "text/plain"]
    assert docs[0].uri == "s3://bucket/kb/a.pdf"
    assert docs[0].metadata["etag"] == "e" and docs[0].metadata["source"] == "s3"
    assert client.calls == [{"Bucket": "bucket", "Prefix": "kb/"}]
