"""Polite web connector: explicit URLs, sitemaps, and an optional shallow crawl."""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Iterator
from urllib.parse import urldefrag, urljoin, urlsplit
from urllib.robotparser import RobotFileParser
from xml.etree import ElementTree

import httpx

from .. import __version__
from ..interfaces import Connector
from ..registry import register
from ..types import RawDocument
from .local import guess_mime

log = logging.getLogger(__name__)

_SITEMAP_NS = "{http://www.sitemaps.org/schemas/sitemap/0.9}"


@register("connector", "web")
class WebConnector(Connector):
    """Fetch pages over HTTP(S). ``doc_id`` is the final, fragment-less URL.

    Pages come from ``urls`` and/or every ``<loc>`` of ``sitemap`` (sitemap
    indexes are followed). With ``crawl_depth > 0`` links found in fetched
    HTML pages are followed breadth-first up to that depth.

    Politeness is not optional: robots.txt is honoured for ``user_agent``,
    requests are sequential with ``delay`` seconds between them, and the
    total is capped by ``max_pages``. A page that fails to download is logged
    and skipped rather than aborting the whole source; note that the runtime
    then treats it as deleted for this run, which is the honest outcome.
    """

    def __init__(
        self,
        urls: list[str] | None = None,
        sitemap: str | None = None,
        max_pages: int = 50,
        same_domain: bool = True,
        crawl_depth: int = 0,
        timeout: float = 20,
        name: str = "web",
        user_agent: str = f"ragline/{__version__}",
        delay: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not urls and not sitemap:
            raise ValueError("web connector needs `urls` and/or `sitemap`")
        self.urls = list(urls or [])
        self.sitemap = sitemap
        self.max_pages = max_pages
        self.same_domain = same_domain
        self.crawl_depth = crawl_depth
        self.timeout = timeout
        self.name = name
        self.user_agent = user_agent
        self.delay = delay
        self._transport = transport
        self._robots: dict[str, RobotFileParser | None] = {}
        self._last_request = 0.0

    # --- HTTP helpers ---------------------------------------------------
    def _get(self, client: httpx.Client, url: str) -> httpx.Response:
        wait = self.delay - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        try:
            return client.get(url)
        finally:
            self._last_request = time.monotonic()

    def _allowed(self, client: httpx.Client, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            rp: RobotFileParser | None = None
            try:
                resp = self._get(client, origin + "/robots.txt")
                if resp.status_code == 200:
                    rp = RobotFileParser()
                    rp.parse(resp.text.splitlines())
            except httpx.HTTPError as e:  # unreachable robots.txt == no restrictions
                log.debug("robots.txt fetch failed for %s: %s", origin, e)
            self._robots[origin] = rp
        rp = self._robots[origin]
        return rp is None or rp.can_fetch(self.user_agent, url)

    # --- discovery --------------------------------------------------------
    def _sitemap_urls(self, client: httpx.Client, url: str, seen: set[str]) -> list[str]:
        if url in seen:
            return []
        seen.add(url)
        resp = self._get(client, url)
        resp.raise_for_status()
        try:
            root = ElementTree.fromstring(resp.content)
        except ElementTree.ParseError as e:
            raise ValueError(f"invalid sitemap XML at {url}: {e}") from e
        locs = [el.text.strip() for el in root.iter(f"{_SITEMAP_NS}loc") if el.text]
        if not locs:  # tolerate sitemaps that omit the namespace
            locs = [el.text.strip() for el in root.iter("loc") if el.text]
        if root.tag.endswith("sitemapindex"):
            out: list[str] = []
            for child in locs:
                out.extend(self._sitemap_urls(client, child, seen))
            return out
        return locs

    @staticmethod
    def _links(html: str, base: str) -> list[str]:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "lxml")
        out = []
        for a in soup.find_all("a", href=True):
            href = urldefrag(urljoin(base, str(a["href"])))[0]
            if urlsplit(href).scheme in ("http", "https"):
                out.append(href)
        return out

    # --- main loop --------------------------------------------------------
    def iter_documents(self) -> Iterator[RawDocument]:
        headers = {"User-Agent": self.user_agent}
        with httpx.Client(
            timeout=self.timeout, follow_redirects=True, headers=headers, transport=self._transport
        ) as client:
            seeds = list(self.urls)
            if self.sitemap:
                seeds.extend(self._sitemap_urls(client, self.sitemap, set()))
            domains = {urlsplit(u).netloc for u in seeds}
            queue: deque[tuple[str, int]] = deque((urldefrag(u)[0], 0) for u in seeds)
            seen: set[str] = set()
            fetched = 0
            while queue and fetched < self.max_pages:
                url, depth = queue.popleft()
                if url in seen:
                    continue
                seen.add(url)
                if not self._allowed(client, url):
                    log.info("robots.txt disallows %s", url)
                    continue
                try:
                    resp = self._get(client, url)
                    resp.raise_for_status()
                except httpx.HTTPError as e:
                    log.warning("web connector: skipping %s: %s", url, e)
                    continue
                fetched += 1
                final_url = urldefrag(str(resp.url))[0]
                ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                mime = ctype or guess_mime(urlsplit(final_url).path)
                yield RawDocument(
                    doc_id=final_url,
                    uri=final_url,
                    data=resp.content,
                    mime=mime,
                    metadata={"source": self.name, "url": final_url, "status": resp.status_code},
                )
                if depth < self.crawl_depth and mime == "text/html":
                    for link in self._links(resp.text, final_url):
                        if self.same_domain and urlsplit(link).netloc not in domains:
                            continue
                        if link not in seen:
                            queue.append((link, depth + 1))
