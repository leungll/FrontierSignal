"""Anthropic's own sites, read from the records their pages embed.

Neither site has an official RSS feed, and community mirrors parse only part of
a page (and silently go stale), so both are read straight from the page data:

  anthropic.com/news, /research, /engineering and the research team pages
                             — news posts, launches, research and engineering
                               write-ups. Each page lists a different slice (many
                               research and engineering posts never reach /news;
                               some Frontier Red Team and Alignment posts appear
                               only on their team page), so all of them are read
                               and merged by URL. Team pages are discovered from
                               the /research page's links, so a new team is picked
                               up without a config change. URLs follow
                               the record's articleType: engineering posts are
                               research records, and /engineering/<slug> redirects
                               to /research/<slug>.
  alignment.anthropic.com    — the Alignment Science blog: a static page of
                               links grouped under month headings (no day dates).
  claude.com/resources/articles — Claude product posts and engineering best
                               practices (e.g. agent-architecture guidance) that
                               never appear on anthropic.com/news.

A page that yields no records at all has changed layout: that raises FetchError,
so it counts toward the source's failure streak and surfaces as a dead source in
the report instead of quietly returning nothing.
"""

from __future__ import annotations

import html as html_lib
import re
from datetime import UTC, datetime, timedelta
from urllib.parse import urljoin

import httpx
import structlog

from radar.models import RawItem, Source
from radar.sources import FetchError
from radar.sources.nextdata import records

log = structlog.get_logger()

ANTHROPIC_SITE = "https://www.anthropic.com"
ALIGNMENT_SITE = "https://alignment.anthropic.com"
CLAUDE_SITE = "https://claude.com"
# Listing pages read for the `anthropic_news` source, merged by URL. Research
# team pages (/research/team/<name>) found on the /research page are added.
ANTHROPIC_SECTIONS = ("news", "research", "engineering")
_TEAM_RE = re.compile(r'href="(/research/team/[a-z0-9-]+)"')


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
        research = rec.get("articleType") == "research"
        section = "research" if research else "news"
        items.append(
            RawItem(
                source_id=source.id,
                source_name=source.name,
                title=title,
                # linkedUrl may be site-relative ("/claude-fable-and-mythos-5-2").
                url=urljoin(f"{ANTHROPIC_SITE}/", rec.get("linkedUrl") or f"{section}/{slug}"),
                summary=(rec.get("summary") or rec.get("seoDescription") or "").strip(),
                published_at=published,
                # Research and engineering write-ups are always reported (see
                # RawItem.featured); news posts compete on score like any item.
                featured=research,
            )
        )
    return items


# alignment.anthropic.com: `<div class="date">November 2026</div>` headings, each
# followed by that month's `<a href="2026/slug/" class="note">` entries.
_ALIGNMENT_RE = re.compile(
    r'<div class="date">\s*(?P<month>[A-Za-z]+ \d{4})\s*</div>'
    r'|<a href="(?P<href>[^"]+)" class="note">\s*<h3>(?P<title>.*?)</h3>'
    r'(?:\s*<div class="description">(?P<desc>.*?)</div>)?',
    re.S,
)


def alignment_items(html: str, source: Source, *, since: datetime) -> list[RawItem]:
    """alignment.anthropic.com posts from the month of `since` onward.

    Posts are dated by month only, so a post can't be placed within its month:
    every post of the current (and, early in a month, the previous) month is
    returned and cross-run dedupe drops the ones already seen. published_at is
    left empty rather than faking a day.
    """
    cutoff = _cutoff(since)
    first = (cutoff.year, cutoff.month)
    month: tuple[int, int] | None = None
    seen_month = False
    items = []
    for m in _ALIGNMENT_RE.finditer(html):
        if m.group("month"):
            seen_month = True
            try:
                d = datetime.strptime(m.group("month"), "%B %Y")
            except ValueError:
                month = None
                continue
            month = (d.year, d.month)
            continue
        if month is None or month < first:
            continue
        title = _text(m.group("title"))
        if not title:
            continue
        items.append(
            RawItem(
                source_id=source.id,
                source_name=source.name,
                title=title,
                url=f"{ALIGNMENT_SITE}/{m.group('href').lstrip('/')}",
                summary=_text(m.group("desc") or ""),
                published_at=None,
                featured=True,
            )
        )
    if not seen_month:
        raise FetchError("no month headings on the page (layout changed?)")
    return items


def _text(fragment: str) -> str:
    """Collapse an HTML fragment to one line of text."""
    return " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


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
    """Every anthropic.com listing page (see module docstring), merged by URL.

    One page failing (an HTTP error, a changed layout) must not lose the others,
    so each is isolated and logged. Only when no page yields records does the
    source fail, with every page's error, so it counts toward the failure streak.
    """
    merged: dict[str, RawItem] = {}
    errors: list[str] = []
    pages = [f"/{section}" for section in ANTHROPIC_SECTIONS]
    for path in pages:  # grows as team pages are discovered
        try:
            html = await _page(client, f"{ANTHROPIC_SITE}{path}", user_agent)
            items = news_items(html, source, since=since)
        except FetchError as exc:
            log.warning("anthropic.page_failed", page=path, error=str(exc))
            errors.append(f"{path}: {exc}")
            continue
        if path == "/research":
            pages.extend(t for t in dict.fromkeys(_TEAM_RE.findall(html)) if t not in pages)
        for item in items:
            merged.setdefault(item.url, item)
    if len(errors) == len(pages):
        raise FetchError("; ".join(errors))
    return list(merged.values())


async def fetch_alignment(
    client: httpx.AsyncClient, source: Source, *, since: datetime, user_agent: str
) -> list[RawItem]:
    return alignment_items(await _page(client, str(source.url), user_agent), source, since=since)


async def fetch_articles(
    client: httpx.AsyncClient, source: Source, *, since: datetime, user_agent: str
) -> list[RawItem]:
    return article_items(await _page(client, str(source.url), user_agent), source, since=since)
