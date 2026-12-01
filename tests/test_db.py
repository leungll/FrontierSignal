import sqlite3
from datetime import UTC, datetime, timedelta

from radar import db
from tests.conftest import make_item


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    return conn


def test_migrate_adds_featured_to_a_v2_database():
    conn = _conn()
    conn.executescript(db.SCHEMA.replace(",\n    featured      INTEGER NOT NULL DEFAULT 0", ""))
    conn.execute("PRAGMA user_version=2")
    conn.execute(
        "INSERT INTO items (canonical_url, source_id, source_name, title, url, first_seen_at)"
        " VALUES ('u', 's', 'S', 't', 'u', '2026-11-01')"
    )
    db.migrate(conn)
    row = conn.execute("SELECT featured FROM items").fetchone()
    assert row["featured"] == 0
    assert conn.execute("PRAGMA user_version").fetchone()[0] == db.SCHEMA_VERSION


def test_unreported_featured_items_are_retried():
    conn = _conn()
    db.migrate(conn)
    sent = make_item("sent", featured=True)
    pending = make_item("pending", featured=True, summary="body")
    regular = make_item("regular")
    db.insert_items(conn, [sent, pending, regular])
    db.mark_reported(conn, [sent.canonical_url])
    retried = db.unreported_featured(conn, days=3)
    assert [(r.title, r.summary, r.featured) for r in retried] == [("pending", "body", True)]
    # Past the retry window it's left alone.
    old = (datetime.now(UTC) - timedelta(days=4)).isoformat()
    conn.execute("UPDATE items SET first_seen_at=?", (old,))
    assert db.unreported_featured(conn, days=3) == []
