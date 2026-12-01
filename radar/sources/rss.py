"""Generic RSS/Atom fetching. Covers ~80% of sources.

Two things this handles that a naive implementation misses:
  1. Conditional requests (ETag/Last-Modified) — a 304 is free for both sides.
  2. Per-source failure isolation — one dead feed must never kill a run.
"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime
from html.parser import HTMLParser
from time import struct_time

import feedparser
import httpx
import structlog
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from radar import db
from radar.models import RawItem, Source
from radar.sources import FetchError, anthropic, github

log = structlog.get_logger()

USER_AGENT = "Frontier-Signal/0.1 (+https://github.com/leungll/FrontierSignal)"

# Sources without a feed, by `kind`. They share the RSS failure accounting below.
PAGE_FETCHERS = {
    "anthropic_news": anthropic.fetch_news,
    "anthropic_alignment": anthropic.fetch_alignment,
    "claude_articles": anthropic.fetch_articles,
    "github_org": github.fetch,
}


class _TextParser(HTMLParser):
    """Feed summaries are often raw HTML (<p>, <ul>, <img alt=...>). Keep the text,
    with a line break per block, so excerpts read as prose wherever they surface."""

    _block_tags = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "blockquote", "pre", "tr"}
    _skip_tags = {"script", "style"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self._skip_tags:
            self._skip += 1
        elif tag in self._block_tags:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._skip_tags and self._skip:
            self._skip -= 1
        elif tag in self._block_tags:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def plain_text(html: str) -> str:
    """HTML fragment → plain text, one line per block, whitespace collapsed."""
    if "<" not in html and "&" not in html:
        return html.strip()
    parser = _TextParser()
    parser.feed(html)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if line)


def _featured(source: Source, entry: dict) -> bool:
    """Whether a feed entry is a priority post (see Source.featured_tags)."""
    if source.featured:
        return True
    if not source.featured_tags:
        return False
    tags = {(t.get("term") or "").strip().lower() for t in entry.get("tags") or []}
    return any(t.lower() in tags for t in source.featured_tags)


def _to_datetime(parsed: struct_time | None) -> datetime | None:
    if not parsed:
        return None
    try:
        return datetime(*parsed[:6], tzinfo=UTC)
    except (TypeError, ValueError):
        return None


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    # Retry transport errors only. A 4xx is a real answer — retrying it is rude
    # and pointless; _raise_for_status below converts those to FetchError.
    retry=retry_if_exception_type(httpx.TransportError),
    reraise=True,
)
async def _get(
    client: httpx.AsyncClient, url: str, etag: str | None, last_modified: str | None
) -> httpx.Response:
    headers = {"User-Agent": USER_AGENT}
    if etag:
        headers["If-None-Match"] = etag
    if last_modified:
        headers["If-Modified-Since"] = last_modified
    return await client.get(url, headers=headers, follow_redirects=True)


async def fetch_source(
    client: httpx.AsyncClient,
    conn: sqlite3.Connection,
    source: Source,
    *,
    since: datetime,
    cap: int,
) -> list[RawItem]:
    """Fetch one source. Raises FetchError; the caller isolates the failure."""
    state = db.get_source_state(conn, source.id)
    etag = state["etag"] if state else None
    last_modified = state["last_modified"] if state else None

    try:
        resp = await _get(client, str(source.url), etag, last_modified)
    except httpx.HTTPError as exc:
        raise FetchError(f"{type(exc).__name__}: {exc}") from exc

    if resp.status_code == 304:
        log.info("source.not_modified", source=source.id)
        db.save_source_success(conn, source.id, etag, last_modified)
        return []

    if resp.status_code >= 400:
        raise FetchError(f"HTTP {resp.status_code}")

    feed = feedparser.parse(resp.content)
    # bozo means malformed XML. feedparser usually recovers, so only fail when
    # it recovered nothing at all.
    if feed.bozo and not feed.entries:
        raise FetchError(f"unparseable feed: {getattr(feed, 'bozo_exception', 'unknown')}")

    items: list[RawItem] = []
    for entry in feed.entries[:cap]:
        link = entry.get("link")
        title = (entry.get("title") or "").strip()
        if not link or not title:
            continue

        published = _to_datetime(entry.get("published_parsed") or entry.get("updated_parsed"))
        # Undated entries are kept: some feeds (e.g. Hugging Face) omit dates,
        # and the DB dedupes by URL anyway.
        if published and published < since:
            continue

        items.append(
            RawItem(
                source_id=source.id,
                source_name=source.name,
                title=title,
                url=link,
                summary=plain_text(entry.get("summary") or "")[:2000],
                published_at=published,
                featured=_featured(source, entry),
            )
        )

    db.save_source_success(
        conn, source.id, resp.headers.get("etag"), resp.headers.get("last-modified")
    )
    log.info("source.ok", source=source.id, count=len(items))
    return items


async def fetch_all(
    conn: sqlite3.Connection,
    sources: list[Source],
    *,
    since: datetime,
    timeout: float,
    concurrency: int,
    cap: int,
) -> tuple[list[RawItem], list[str]]:
    """Fetch every source concurrently. Returns (items, dead_source_ids)."""
    sem = asyncio.Semaphore(concurrency)
    dead: list[str] = []
    all_items: list[RawItem] = []

    async with httpx.AsyncClient(timeout=timeout, http2=False) as client:

        async def one(src: Source) -> list[RawItem]:
            async with sem:
                try:
                    if src.kind == "rss":
                        return await fetch_source(client, conn, src, since=since, cap=cap)
                    return await _fetch_page(client, conn, src, since=since, cap=cap)
                except Exception as exc:  # isolation: never let one feed kill the run
                    error = str(exc)[:300]
                    fails = db.save_source_failure(conn, src.id, error)
                    log.warning("source.failed", source=src.id, error=error, streak=fails)
                    if fails >= 3:
                        dead.append(f"{src.id}: {error}")
                    return []

        for result in await asyncio.gather(*(one(s) for s in sources)):
            all_items.extend(result)

    return all_items, dead


async def _fetch_page(
    client: httpx.AsyncClient,
    conn: sqlite3.Connection,
    source: Source,
    *,
    since: datetime,
    cap: int,
) -> list[RawItem]:
    """Fetch one feedless source. Raises FetchError; the caller isolates the failure."""
    fetcher = PAGE_FETCHERS[source.kind]
    try:
        items = await fetcher(client, source, since=since, user_agent=USER_AGENT)
    except (httpx.HTTPError, ValueError, KeyError) as exc:  # malformed page data
        raise FetchError(f"{type(exc).__name__}: {exc}") from exc
    if source.featured:
        items = [i.model_copy(update={"featured": True}) for i in items]
    db.save_source_success(conn, source.id, None, None)
    log.info("source.ok", source=source.id, count=len(items))
    return items[:cap]
