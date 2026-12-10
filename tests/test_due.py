"""The gate that picks which hourly workflow event sends the report."""

import importlib.util
from datetime import datetime
from zoneinfo import ZoneInfo

from radar.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location("due", REPO_ROOT / "scripts" / "due.py")
due = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(due)

LA = ZoneInfo("America/Los_Angeles")


def at(hour, minute=17, day=9):  # 2026-12-09 is a Wednesday
    return datetime(2026, 12, day, hour, minute, tzinfo=LA)


def test_skips_before_the_hour():
    ok, reason = due.decide(at(7, 59), 8, None, [])
    assert not ok and "before 08:00" in reason


def test_first_event_after_the_hour_sends():
    assert due.decide(at(8, 0), 8, None, [])[0]
    assert due.decide(at(17), 8, None, [])[0]


def test_skips_once_sent_today():
    ok, reason = due.decide(at(9), 8, None, ["failure", "success"])
    assert not ok and reason == "already sent today"


def test_retries_after_failures_up_to_the_limit():
    assert due.decide(at(9), 8, None, ["failure", "cancelled"])[0]
    ok, reason = due.decide(at(9), 8, None, ["failure"] * due.MAX_ATTEMPTS)
    assert not ok and "failed attempts" in reason


def test_weekly_only_on_its_weekday():
    assert not due.decide(at(9, day=9), 8, 6, [])[0]  # Wednesday
    assert due.decide(at(9, day=12), 8, 6, [])[0]  # Saturday
