import json
from datetime import UTC, datetime

import pytest

from radar.models import Source
from radar.sources import FetchError
from radar.sources.anthropic import article_items, news_items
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
