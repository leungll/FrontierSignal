import json

from radar.models import RunStats
from radar.notify import lark
from tests.conftest import make_item


def _items():
    items = [
        make_item(
            "P0 item",
            llm_score=9,
            priority="P0",
            summary="内容 summary",
            url="https://a",
        ),
        make_item("P1 item", llm_score=7, priority="P1", summary="another", url="https://b"),
    ]
    items[0].why_it_matters = "重要原因"
    return items


def test_card_is_schema_2_with_p0_and_collapsible_p1():
    card = lark.build_card(_items(), RunStats(found=100, new=100, reported=2), "2026-08-12")
    assert card["msg_type"] == "interactive"
    assert card["card"]["schema"] == "2.0"
    tags = [e.get("tag") for e in card["card"]["body"]["elements"]]
    assert "collapsible_panel" in tags
    panel = next(e for e in card["card"]["body"]["elements"] if e.get("tag") == "collapsible_panel")
    assert panel["expanded"] is False
    p0_blocks = [
        e
        for e in card["card"]["body"]["elements"]
        if e.get("tag") == "markdown" and e.get("content", "").startswith("**1. [")
    ]
    assert len(p0_blocks) == 1
    assert "Src · score 9.0/10" in p0_blocks[0]["content"]
    assert "**为什么重要**" in p0_blocks[0]["content"]
    assert "<text_tag" not in p0_blocks[0]["content"]


def test_language_switches_labels():
    items = _items()
    zh = lark.build_card(items, RunStats(found=1, new=1, reported=2), "d", language="zh")
    en = lark.build_card(items, RunStats(found=1, new=1, reported=2), "d", language="en")
    zh_md = "\n".join(e.get("content", "") for e in zh["card"]["body"]["elements"])
    en_md = "\n".join(e.get("content", "") for e in en["card"]["body"]["elements"])
    assert "必读" in zh_md and "Must-read" in en_md


def test_sign_is_valid_base64():
    import base64

    sig = lark.sign("1699999999", "secret")
    base64.b64decode(sig)  # raises if invalid


def test_fit_to_limit_under_max():
    card = lark.build_card(_items(), RunStats(found=1, new=1, reported=2), "d")
    payload = lark.fit_to_limit(card)
    assert len(payload.encode()) < lark.MAX_BYTES
    json.loads(payload)  # still valid JSON


def test_empty_report_renders():
    card = lark.build_card([], RunStats(found=0, new=0, reported=0), "d")
    assert card["card"]["schema"] == "2.0"


def test_dead_source_notice_includes_specific_error():
    stats = RunStats(
        found=1,
        new=1,
        reported=1,
        dead_sources=["bair: ReadTimeout: request timed out"],
    )
    card = lark.build_card(_items()[:1], stats, "d")
    payload = json.dumps(card, ensure_ascii=False)
    assert "bair: ReadTimeout: request timed out" in payload
    assert "每次运行均已自动重试" in payload


def test_daily_card_keeps_detailed_summary():
    item = make_item("Detailed", summary="A" * 600, url="https://example.com/detailed")
    card = lark.build_card([item], RunStats(found=1, new=1, reported=1), "d")
    payload = json.dumps(card)
    assert "A" * 600 in payload


def test_daily_card_visually_separates_summary_and_why():
    item = make_item(
        "Structured",
        summary="核心方法。关键结果。适用限制。",
        url="https://example.com/structured",
        priority="P0",
    )
    item.why_it_matters = "这会影响工程选型。"
    card = lark.build_card([item], RunStats(found=1, new=1, reported=1), "d")
    block = next(
        element["content"]
        for element in card["card"]["body"]["elements"]
        if element.get("tag") == "markdown" and "Structured" in element.get("content", "")
    )
    assert "**内容摘要**\n- 核心方法。\n- 关键结果。\n- 适用限制。" in block
    assert "\n\n**为什么重要**\n这会影响工程选型。" in block


def test_connection_test_card_has_no_report_stats():
    card = lark.build_test_card("en")
    payload = json.dumps(card)
    assert "Connection successful" in payload
    assert "Found" not in payload
    assert card["card"]["header"]["template"] == "green"


def test_daily_card_contains_no_emoji():
    card = lark.build_card(_items(), RunStats(found=2, new=2, reported=2), "d")
    payload = json.dumps(card, ensure_ascii=False)
    assert not any(symbol in payload for symbol in "🧠📊🔴🟡📈⏱️⚠️")


def test_daily_card_uses_plain_editorial_layout():
    card = lark.build_card(
        _items(),
        RunStats(found=24, new=24, reported=2),
        "d",
        trend="trend",
        reading="reading",
    )
    elements = card["card"]["body"]["elements"]
    assert elements[0]["tag"] == "markdown"
    assert elements[0]["content"] == "发现 24  ·  过滤 22  ·  精选 2"
    assert not any(e.get("tag") == "column_set" for e in elements)
    assert {e.get("element_id") for e in elements} >= {"trend_block", "reading_block"}


def test_weekly_card_uses_section_headers_and_separate_panels():
    sections = {
        "trends": "1. trend",
        "papers": "- [Paper](https://paper.example)",
        "direction": "direction body",
        "reading_plan": "1. [Read](https://read.example)",
    }
    order = [
        ("trends", "## 📈 Top 5 技术趋势"),
        ("papers", "## 📄 重要论文"),
        ("direction", "## 🧭 行业方向"),
        ("reading_plan", "## 📚 下周阅读计划"),
    ]
    card = lark.build_weekly_card(sections, order, "Week of 2026-08-22")
    elements = card["card"]["body"]["elements"]
    markdown = [e["content"] for e in elements if e.get("tag") == "markdown"]
    panels = [e for e in elements if e.get("tag") == "collapsible_panel"]

    assert "**📈 Top 5 技术趋势**" in markdown
    assert any("[Paper](https://paper.example)" in block for block in markdown)
    assert [p["header"]["title"]["content"] for p in panels] == [
        "🧭 行业方向",
        "📚 下周阅读计划",
    ]


def test_alert_card_is_red_and_carries_message():
    card = lark.build_alert_card("**LLM down**", "zh")
    assert card["card"]["header"]["template"] == "red"
    assert card["card"]["body"]["elements"][0]["content"] == "**LLM down**"


def test_busy_day_keeps_every_p1_link():
    # Far over the 30KB card limit: P1 items lose their summaries before any
    # item is dropped, so every priority post still reaches the reader.
    long = "很长的摘要 " * 400
    items = [
        make_item(f"P1 item {n}", llm_score=7, summary=long, url=f"https://x/{n}")
        for n in range(14)
    ]
    card = lark.build_card(items, RunStats(found=14, new=14, reported=14), "d")
    payload = lark.fit_to_limit(card)
    assert len(payload.encode()) < lark.MAX_BYTES
    for n in range(14):
        assert f"https://x/{n}" in payload
