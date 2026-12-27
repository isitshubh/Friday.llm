"""Live web search and page reading for FRIDAY (no API key needed).

Search uses DuckDuckGo's HTML endpoint (with Wikipedia API as a fallback) and
page fetching strips HTML into readable text. Everything is read-only, bounded
by config caps and restricted to public http(s) URLs.
"""
from __future__ import annotations

import html as html_lib
import ipaddress
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qs, quote, unquote, urlparse

import httpx

# Descriptive UA: Wikipedia rejects generic browser strings from CLI clients
# with HTTP 429, while DuckDuckGo serves results normally.
BROWSER_UA = "FRIDAY/1.0 (Termux assistant; local CLI)"
DDG_URL = "https://html.duckduckgo.com/html/"
WIKI_API = "https://en.wikipedia.org/w/api.php"
MAX_FETCH_BYTES = 512_000


class WebError(Exception):
    """Actionable user-facing web error."""


@dataclass
class WebResult:
    title: str
    url: str
    snippet: str = ""


@dataclass
class WebFetchResult:
    url: str
    title: str
    text: str
    truncated: bool = False


def _normalize_ddg_url(href: str) -> str:
    href = (href or "").strip()
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg")
        if target:
            return unquote(target[0]).strip()
    if href.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg")
        if target:
            return unquote(target[0]).strip()
    return href


class _DDGParser(HTMLParser):
    """Extract result__a title/url + result__snippet pairs from DuckDuckGo HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[WebResult] = []
        self._in_title = False
        self._in_snippet = False
        self._snippet_end = ""
        self._title: list[str] = []
        self._snippet: list[str] = []
        self._url = ""

    def _flush(self) -> None:
        title = re.sub(r"\s+", " ", "".join(self._title)).strip()
        snippet = re.sub(r"\s+", " ", "".join(self._snippet)).strip()
        url = self._url
        parsed = urlparse(url)
        if title and parsed.scheme in ("http", "https") and parsed.netloc:
            self.results.append(WebResult(title=title, url=url, snippet=snippet))
        self._title, self._snippet, self._url = [], [], ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_map = dict(attrs)
        classes = (attrs_map.get("class") or "").split()
        if tag == "a" and "result__a" in classes:
            self._flush()
            self._in_title = True
            self._url = _normalize_ddg_url(attrs_map.get("href") or "")
        elif "result__snippet" in classes:
            self._in_snippet = True
            self._snippet_end = tag

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
        if self._in_snippet and tag == self._snippet_end:
            self._in_snippet = False
            self._snippet_end = ""

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title.append(data)
        elif self._in_snippet:
            self._snippet.append(data)

    def close(self) -> None:
        super().close()
        self._flush()


def parse_ddg_results(html_text: str, limit: int | None = None) -> list[WebResult]:
    parser = _DDGParser()
    try:
        parser.feed(html_text or "")
        parser.close()
    except Exception:
        pass
    results = parser.results
    if limit is not None:
        results = results[: max(1, int(limit))]
    return results


_STRIP_TAGS_RE = re.compile(r"<[^>]+>")


def _plain_fragment(fragment: str) -> str:
    return re.sub(r"\s+", " ", html_lib.unescape(_STRIP_TAGS_RE.sub("", fragment or ""))).strip()


class _TextExtractor(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "canvas"}
    BLOCK_TAGS = {
        "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article",
        "header", "footer", "main", "aside", "h1", "h2", "h3", "h4", "h5", "h6",
        "pre", "blockquote", "hr", "form", "nav",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.body_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if tag == "title":
            self._in_title = True
            return
        if tag in self.BLOCK_TAGS and self._skip_depth == 0:
            self.body_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag == "title":
            self._in_title = False
            return
        if tag in self.BLOCK_TAGS and self._skip_depth == 0:
            self.body_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
            return
        if self._skip_depth == 0:
            self.body_parts.append(data)


def html_to_text(markup: str, max_chars: int) -> tuple[str, str, bool]:
    """Return (title, readable text, truncated) from HTML markup."""
    parser = _TextExtractor()
    try:
        parser.feed(markup or "")
        parser.close()
    except Exception:
        pass
    title = re.sub(r"\s+", " ", "".join(parser.title_parts)).strip()
    lines: list[str] = []
    for raw in "".join(parser.body_parts).splitlines():
        line = re.sub(r"[ \t\r\f\v]+", " ", raw).strip()
        if line:
            lines.append(line)
    text = "\n".join(lines)
    limit = max(200, int(max_chars))
    truncated = len(text) > limit
    if truncated:
        text = text[:limit].rstrip() + "\n… [page text truncated]"
    return title, text, truncated


def _validate_public_url(url: str) -> str:
    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise WebError("Only public http(s) URLs can be fetched.")
    if parsed.username or parsed.password:
        raise WebError("URLs with embedded credentials are not allowed.")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise WebError("URL has no hostname.")
    if host in ("localhost",) or host.endswith(".local") or host.endswith(".internal"):
        raise WebError("Refusing to fetch local/private hosts — only public web pages are allowed.")
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return url
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        raise WebError("Refusing to fetch private/local IP addresses — only public web pages are allowed.")
    return url


class WebClient:
    """Small async web helper with bounded time/output and injectable transport."""

    def __init__(self, cfg: dict, transport: httpx.AsyncBaseTransport | None = None):
        self.cfg = cfg
        self._transport = transport

    @property
    def web_cfg(self) -> dict:
        return self.cfg.get("web", {}) if isinstance(self.cfg.get("web"), dict) else {}

    @property
    def enabled(self) -> bool:
        return bool(self.web_cfg.get("enabled", True))

    @property
    def timeout(self) -> float:
        try:
            return max(1.0, float(self.web_cfg.get("timeout", 10.0)))
        except (TypeError, ValueError):
            return 10.0

    @property
    def max_results(self) -> int:
        try:
            return max(1, min(10, int(self.web_cfg.get("max_results", 5))))
        except (TypeError, ValueError):
            return 5

    @property
    def max_page_chars(self) -> int:
        try:
            return max(200, min(20000, int(self.web_cfg.get("max_page_chars", 4000))))
        except (TypeError, ValueError):
            return 4000

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=self._transport,
            follow_redirects=True,
            timeout=httpx.Timeout(self.timeout, connect=min(5.0, self.timeout)),
            headers={"User-Agent": BROWSER_UA},
        )

    async def _duckduckgo(self, client: httpx.AsyncClient, query: str, limit: int) -> list[WebResult]:
        resp = await client.post(
            DDG_URL,
            data={"q": query, "b": ""},
            headers={"Accept": "text/html,application/xhtml+xml"},
        )
        if resp.status_code >= 400:
            raise WebError(f"DuckDuckGo answered HTTP {resp.status_code}")
        return parse_ddg_results(resp.text, limit=limit)

    async def _wikipedia(self, client: httpx.AsyncClient, query: str, limit: int) -> list[WebResult]:
        resp = await client.get(
            WIKI_API,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": limit,
                "utf8": 1,
            },
            headers={"Accept": "application/json"},
        )
        if resp.status_code >= 400:
            raise WebError(f"Wikipedia answered HTTP {resp.status_code}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise WebError("Wikipedia returned invalid JSON") from exc
        hits = ((data.get("query") or {}).get("search") or []) if isinstance(data, dict) else []
        out: list[WebResult] = []
        for hit in hits[:limit]:
            title = str(hit.get("title") or "").strip()
            if not title:
                continue
            snippet = _plain_fragment(str(hit.get("snippet") or ""))
            url = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()_-")
            out.append(WebResult(title=title, url=url, snippet=snippet))
        return out

    async def search(self, query: str, limit: int | None = None) -> list[WebResult]:
        query = re.sub(r"\s+", " ", query or "").strip()
        if not query:
            raise WebError("Search query is empty.")
        if not self.enabled:
            raise WebError("Web search is disabled (set web.enabled=true in data/config.json).")
        want = self.max_results if limit is None else max(1, min(10, int(limit)))
        ddg_error = ""
        async with self._client() as client:
            try:
                results = await self._duckduckgo(client, query, want)
                if results:
                    return results
                ddg_error = "DuckDuckGo returned no results"
            except (WebError, httpx.HTTPError) as exc:
                ddg_error = str(exc) or type(exc).__name__
            try:
                results = await self._wikipedia(client, query, want)
                if results:
                    return results
            except (WebError, httpx.HTTPError) as exc:
                wiki_error = str(exc) or type(exc).__name__
            else:
                wiki_error = "Wikipedia returned no results"
        raise WebError(
            f"No web results for '{query}' ({ddg_error}; {wiki_error}). "
            "Check your internet connection and try a more specific query."
        )

    async def fetch(self, url: str) -> WebFetchResult:
        url = _validate_public_url(url)
        if not self.enabled:
            raise WebError("Web access is disabled (set web.enabled=true in data/config.json).")
        try:
            async with self._client() as client:
                async with client.stream(
                    "GET",
                    url,
                    headers={"Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1"},
                ) as resp:
                    if resp.status_code >= 400:
                        raise WebError(f"Page returned HTTP {resp.status_code}: {url}")
                    ctype = (resp.headers.get("content-type") or "").lower()
                    if ctype and not any(
                        kind in ctype
                        for kind in ("text/html", "application/xhtml", "text/plain", "application/json", "text/xml")
                    ):
                        raise WebError(f"Not a readable text page ({ctype}): {url}")
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in resp.aiter_bytes():
                        chunks.append(chunk)
                        total += len(chunk)
                        if total >= MAX_FETCH_BYTES:
                            break
                    raw = b"".join(chunks)[:MAX_FETCH_BYTES]
                    final_url = str(resp.url)
                    encoding = resp.encoding or "utf-8"
        except WebError:
            raise
        except httpx.HTTPError as exc:
            raise WebError(f"Could not fetch {url}: {type(exc).__name__}: {exc}") from exc
        text_raw = raw.decode(encoding, errors="replace")
        if "html" in ctype or "xml" in ctype or "<html" in text_raw[:500].lower():
            title, text, truncated = html_to_text(text_raw, self.max_page_chars)
        else:
            title = ""
            parsed = urlparse(final_url)
            compact = "\n".join(
                re.sub(r"[ \t]+", " ", ln).strip() for ln in text_raw.splitlines() if ln.strip()
            )
            limit = max(200, int(self.max_page_chars))
            truncated = len(compact) > limit
            text = compact[:limit].rstrip()
            if truncated:
                text += "\n… [page text truncated]"
            title = parsed.netloc
        if not text.strip():
            raise WebError(f"Page had no readable text: {final_url}")
        return WebFetchResult(url=final_url, title=title, text=text, truncated=truncated)

    @staticmethod
    def format_results(query: str, results: list[WebResult]) -> str:
        lines = [f"Live web results for '{query}':"]
        for i, r in enumerate(results, 1):
            lines.append(f"{i}. {r.title}")
            lines.append(f"   {r.url}")
            if r.snippet:
                lines.append(f"   {r.snippet}")
        return "\n".join(lines)
