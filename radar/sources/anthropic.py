"""Anthropic's own sites, read from the records their pages embed.

Neither site has an official RSS feed, and community mirrors parse only part of
a page (and silently go stale), so both are read straight from the page data:

  anthropic.com/news         — every news post and research write-up, launches
                               included. URLs follow the record's articleType.
  claude.com/resources/articles — Claude product posts and engineering best
                               practices (e.g. agent-architecture guidance) that
                               never appear on anthropic.com/news.

A page that yields no records at all has changed layout: that raises FetchError,
so it counts toward the source's failure streak and surfaces as a dead source in
the report instead of quietly returning nothing.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx

from radar.models import RawItem, Source
from radar.sources import FetchError
from radar.sources.nextdata import records

ANTHROPIC_SITE = "https://www.anthropic.com"
CLAUDE_SITE = "https://claude.com"


async def _page(client: httpx.AsyncClient, url: str, user_agent: str) -> str:
    try:
        resp = await client.get(url, headers={"User-Agent": user_agent}, follow_redirects=True)
    except httpx.HTTPError as exc:
        raise FetchError(f"{type(exc).__name__}: {exc}") from exc
    if resp.status_code >= 400:
        raise FetchError(f"HTTP {resp.status_code}")
    return resp.text


def _date(value: object) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value)).replace(tzinfo=UTC)
    except ValueError:
        return None


def _cutoff(since: datetime) -> datetime:
    # Records carry a date, not a time: a post dated today may have gone up after
    # the last run, so look back one extra day. Cross-run dedupe drops repeats.
    return since - timedelta(days=1)


def news_items(html: str, source: Source, *, since: datetime) -> list[RawItem]:
    """anthropic.com/news `article` records published since `since`."""
    found = records(html, "article")
    if not found:
        raise FetchError("no article records on the page (layout changed?)")
    items = []
    for rec in found:
        slug = (rec.get("slug") or {}).get("current")
        published = _date(rec.get("publishedOn"))
        title = (rec.get("title") or "").strip()
        if not slug or not title or published is None or published < _cutoff(since):
            continue
        section = "research" if rec.get("articleType") == "research" else "news"
        items.append(
            RawItem(
                source_id=source.id,
                source_name=source.name,
                title=title,
                url=rec.get("linkedUrl") or f"{ANTHROPIC_SITE}/{section}/{slug}",
                summary=(rec.get("summary") or rec.get("seoDescription") or "").strip(),
                published_at=published,
            )
        )
    return items


def article_items(html: str, source: Source, *, since: datetime) -> list[RawItem]:
    """claude.com/resources/articles `blogPost` records published since `since`."""
    found = records(html, "blogPost")
    if not found:
        raise FetchError("no blogPost records on the page (layout changed?)")
    items = []
    for rec in found:
        slug = rec.get("slug")
        url = rec.get("externalUrl") or (slug and f"{CLAUDE_SITE}/resources/articles/{slug}")
        published = _date(rec.get("date"))
        title = (rec.get("title") or "").strip()
        if not url or not title or published is None or published < _cutoff(since):
            continue
        items.append(
            RawItem(
                source_id=source.id,
                source_name=source.name,
                title=title,
                url=url,
                summary=(rec.get("excerpt") or "").strip(),
                published_at=published,
            )
        )
    return items


async def fetch_news(
    client: httpx.AsyncClient, source: Source, *, since: datetime, user_agent: str
) -> list[RawItem]:
    return news_items(await _page(client, str(source.url), user_agent), source, since=since)


async def fetch_articles(
    client: httpx.AsyncClient, source: Source, *, since: datetime, user_agent: str
) -> list[RawItem]:
    return article_items(await _page(client, str(source.url), user_agent), source, since=since)
