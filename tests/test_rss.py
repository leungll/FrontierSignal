import asyncio

from radar import db
from radar.models import Source
from radar.sources import rss


def test_dead_source_contains_latest_error_after_three_failed_runs(monkeypatch, tmp_path):
    async def fail(*args, **kwargs):
        raise rss.FetchError("ReadTimeout: request timed out")

    monkeypatch.setattr(rss, "fetch_source", fail)
    source = Source(
        id="bair",
        name="BAIR",
        url="https://bairblog.github.io/feed.xml",
    )

    with db.connect(tmp_path / "radar.db") as conn:
        db.migrate(conn)
        dead = []
        for _ in range(3):
            _, dead = asyncio.run(
                rss.fetch_all(
                    conn,
                    [source],
                    since=db.fetch_since(conn, 3),
                    timeout=1,
                    concurrency=1,
                    cap=10,
                )
            )

    assert dead == ["bair: ReadTimeout: request timed out"]


def test_broken_page_source_becomes_dead_like_a_feed(monkeypatch, tmp_path):
    async def layout_changed(*args, **kwargs):
        raise rss.FetchError("no article records on the page (layout changed?)")

    monkeypatch.setitem(rss.PAGE_FETCHERS, "anthropic_news", layout_changed)
    source = Source(
        id="anthropic",
        name="Anthropic",
        url="https://www.anthropic.com/news",
        kind="anthropic_news",
    )

    with db.connect(tmp_path / "radar.db") as conn:
        db.migrate(conn)
        dead = []
        for _ in range(3):
            _, dead = asyncio.run(
                rss.fetch_all(
                    conn,
                    [source],
                    since=db.fetch_since(conn, 3),
                    timeout=1,
                    concurrency=1,
                    cap=10,
                )
            )

    assert dead == ["anthropic: no article records on the page (layout changed?)"]


def test_plain_text_strips_feed_html():
    html = (
        "<p>Opus 4.5 crossed a <strong>tipping point</strong> &amp; more.</p>"
        "<ul><li>Tree Appreciator</li><li>Emberwick</li></ul>"
        '<p><img alt="Photo of a keynote stage"><script>x()</script>End.</p>'
    )
    assert rss.plain_text(html) == (
        "Opus 4.5 crossed a tipping point & more.\nTree Appreciator\nEmberwick\nEnd."
    )


def test_plain_text_leaves_plain_summaries_alone():
    assert rss.plain_text("  76 points · 86 comments on Hacker News. ") == (
        "76 points · 86 comments on Hacker News."
    )


def test_featured_tags_mark_only_matching_categories():
    from radar.models import Source
    from radar.sources.rss import _featured

    src = Source(
        id="openai",
        name="OpenAI",
        url="https://openai.com/news/rss.xml",
        featured_tags=["Research", "Safety & Alignment"],
    )
    assert _featured(src, {"tags": [{"term": "Research"}]})
    assert _featured(src, {"tags": [{"term": "safety & alignment"}]})
    assert not _featured(src, {"tags": [{"term": "Startup"}]})
    assert not _featured(src, {})  # untagged customer stories
    everything = Source(id="x", name="X", url="https://x.example/rss", featured=True)
    assert _featured(everything, {})
