import asyncio
import json
from datetime import UTC, datetime

import httpx
import pytest

from radar.models import Source
from radar.sources import FetchError
from radar.sources.anthropic import alignment_items, article_items, fetch_news, news_items
from radar.sources.nextdata import records

_SINCE = datetime(2026, 10, 20, tzinfo=UTC)
_NEWS = Source(id="anthropic", name="Anthropic", url="https://www.anthropic.com/news")
_CLAUDE = Source(id="claude", name="Claude Blog", url="https://claude.com/resources/articles")


def _compact(records: list[dict]) -> str:
    return json.dumps(records, separators=(",", ":"))  # pages embed compact JSON


def _page(payload: str, split_at: int) -> str:
    """Shape of a Next.js page: the RSC payload as JS-string chunks, split mid-record."""
    chunks = [payload[:split_at], payload[split_at:]]
    return "".join(
        f"<script>self.__next_f.push([1,{json.dumps(c)}])</script>" for c in chunks
    )


def test_records_joins_chunks_and_keeps_fullest_copy():
    payload = (
        '1:{"_id":"a","_type":"article","title":"Short"}'
        '2:{"_id":"a","_type":"article","title":"Full","slug":{"current":"x"}}'
        '3:{"_id":"b","_type":"footerLink","title":"Careers"}'
    )
    found = records(_page(payload, split_at=60), "article")
    assert found == [{"_id": "a", "_type": "article", "title": "Full", "slug": {"current": "x"}}]


def test_news_items_build_urls_from_article_type_and_drop_old_posts():
    payload = _compact(
        [
            {"_id": "1", "_type": "article", "title": "LLMs make formal verification feasible",
             "slug": {"current": "formal-verification"}, "articleType": "research",
             "publishedOn": "2026-10-22", "seoDescription": "Proving code bug-free."},
            {"_id": "2", "_type": "article", "title": "Donating Agent Skills",
             "slug": {"current": "donating-agent-skills"}, "articleType": "news",
             "publishedOn": "2026-10-22", "summary": "An open standard."},
            {"_id": "3", "_type": "article", "title": "Claude Opus 4.1",
             "slug": {"current": "claude-opus-4-1"}, "articleType": "news",
             "publishedOn": "2025-08-05"},
        ]
    )
    items = news_items(_page(payload, split_at=100), _NEWS, since=_SINCE)
    assert [(i.url, i.summary) for i in items] == [
        ("https://www.anthropic.com/research/formal-verification", "Proving code bug-free."),
        ("https://www.anthropic.com/news/donating-agent-skills", "An open standard."),
    ]


def test_article_items_prefer_external_url():
    payload = _compact(
        [
            {"_id": "1", "_type": "blogPost",
             "title": "Building agents: When to fold subagents into your main agent loop ",
             "slug": "building-agents-when-to-fold-subagents-into-your-main-agent-loop",
             "externalUrl": None, "date": "2026-10-22", "excerpt": "Fewer subagents."},
            {"_id": "2", "_type": "blogPost", "title": "Formal verification", "slug": None,
             "externalUrl": "https://www.anthropic.com/research/formal-verification",
             "date": "2026-10-22", "excerpt": ""},
        ]
    )
    items = article_items(_page(payload, split_at=80), _CLAUDE, since=_SINCE)
    assert [(i.title, i.url) for i in items] == [
        (
            "Building agents: When to fold subagents into your main agent loop",
            "https://claude.com/resources/articles/"
            "building-agents-when-to-fold-subagents-into-your-main-agent-loop",
        ),
        ("Formal verification", "https://www.anthropic.com/research/formal-verification"),
    ]


def test_layout_change_is_a_fetch_error_not_an_empty_result():
    html = _page('{"_id":"a","_type":"featuredGridLink","title":"Old layout"}', split_at=10)
    with pytest.raises(FetchError):
        news_items(html, _NEWS, since=_SINCE)
    with pytest.raises(FetchError):
        article_items(html, _CLAUDE, since=_SINCE)


# --- anthropic.com: /news + /research + /engineering + team pages --------------

def _listing(*recs: dict, links: str = "") -> str:
    """A listing page as anthropic.com serves it: page-data records, plus links."""
    return links + _page(_compact(list(recs)), split_at=40)


def _rec(rid: str, slug: str, kind: str, date: str, title: str | None = None, **extra) -> dict:
    return {"_id": rid, "_type": "article", "title": title or slug, "slug": {"current": slug},
            "articleType": kind, "publishedOn": date, **extra}


_SAFETY = _rec("s", "building-strong-safety-evaluations", "research", "2026-11-13",
               "Building strong safety evaluations")
_RUST = _rec("r", "migrating-api-to-rust", "research", "2026-11-25",
             "Migrating our Messages API to Rust")
_LAUNCH = _rec("l", "claude-fable-and-mythos-5-2", "news", "2026-11-09",
               linkedUrl="/claude-fable-and-mythos-5-2")
_REDTEAM = _rec("t", "self-replicating-ai", "research", "2026-11-12")


def _client(pages: dict[str, tuple[int, str]]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        status, body = pages.get(request.url.path, (404, ""))
        return httpx.Response(status, text=body)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _fetch(pages):
    async with _client(pages) as client:
        return await fetch_news(client, _NEWS, since=_SINCE, user_agent="test")


def test_fetch_news_merges_all_listing_pages():
    team = '<a href="/research/team/frontier-red-team">Frontier Red Team</a>'
    items = asyncio.run(_fetch({
        "/news": (200, _listing(_LAUNCH, _RUST)),
        # building-strong-safety-evaluations is listed only on /research and
        # /engineering, never on /news (the 2026-11 miss).
        "/research": (200, _listing(_SAFETY, _RUST, links=team)),
        "/engineering": (200, _listing(_SAFETY, _RUST)),
        "/research/team/frontier-red-team": (200, _listing(_REDTEAM)),
    }))
    by_url = {i.url: i for i in items}
    assert sorted(by_url) == [
        "https://www.anthropic.com/claude-fable-and-mythos-5-2",  # relative linkedUrl
        "https://www.anthropic.com/research/building-strong-safety-evaluations",
        "https://www.anthropic.com/research/migrating-api-to-rust",
        "https://www.anthropic.com/research/self-replicating-ai",  # team page only
    ]
    # Research-type records (research, engineering, team pages) are priority
    # posts; company news competes on score.
    assert by_url["https://www.anthropic.com/research/migrating-api-to-rust"].featured
    assert not by_url["https://www.anthropic.com/claude-fable-and-mythos-5-2"].featured


def test_one_failing_page_does_not_lose_the_others():
    items = asyncio.run(_fetch({
        "/news": (503, ""),
        "/research": (200, _listing(_SAFETY)),
        "/engineering": (200, "<html>new layout</html>"),
    }))
    assert [i.title for i in items] == ["Building strong safety evaluations"]


def test_every_page_failing_is_a_fetch_error():
    with pytest.raises(FetchError, match="/news.*/research.*/engineering"):
        asyncio.run(_fetch({
            "/news": (503, ""),
            "/research": (200, "<html>new layout</html>"),
            "/engineering": (404, ""),
        }))


# --- alignment.anthropic.com -------------------------------------------------

_ALIGNMENT = Source(id="anthropic_alignment", name="Anthropic Alignment Science",
                    url="https://alignment.anthropic.com/", kind="anthropic_alignment")

_ALIGNMENT_HTML = """
<div class="toc">
    <div class="date">November 2026</div>
    <a href="2026/worse-together/" class="note">
        <h3>Worse Together: How Performance Breaks Down in Multi-User Multi-Agent Teams</h3>
        <div class="description">
            When several users each delegate to their own agent &amp; those agents meet.
        </div>
    </a>
    <div class="date">October 2026</div>
    <a href="2026/sleight-bench/" class="note">
        <h3>SleightBench</h3>
        <div class="description">A benchmark.</div>
    </a>
</div>
"""


def test_alignment_items_keep_posts_from_the_month_of_since():
    items = alignment_items(_ALIGNMENT_HTML, _ALIGNMENT, since=datetime(2026, 11, 20, tzinfo=UTC))
    assert [(i.url, i.summary, i.featured, i.published_at) for i in items] == [
        ("https://alignment.anthropic.com/2026/worse-together/",
         "When several users each delegate to their own agent & those agents meet.", True, None),
    ]
    # Early in a month the one-day lookback reaches the previous month.
    early = alignment_items(_ALIGNMENT_HTML, _ALIGNMENT, since=datetime(2026, 11, 1, tzinfo=UTC))
    assert [i.title for i in early][-1] == "SleightBench"


def test_alignment_layout_change_is_a_fetch_error():
    with pytest.raises(FetchError):
        alignment_items("<html><a href='x'>x</a></html>", _ALIGNMENT, since=_SINCE)
