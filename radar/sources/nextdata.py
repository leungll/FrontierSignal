"""Read the CMS records a Next.js page embeds in its HTML.

anthropic.com and claude.com publish no RSS, but every page ships its content as
React Server Component payload: `self.__next_f.push([1,"…"])` script chunks whose
string arguments, decoded and joined, hold the page's records as plain JSON
objects (`{"_id":"…","_type":"article",…}`). A record can straddle two chunks, so
the chunks are decoded and joined before any object is parsed.
"""

from __future__ import annotations

import json
import re

_CHUNK_RE = re.compile(r'self\.__next_f\.push\(\[1,"((?:[^"\\]|\\.)*)"\]\)')


def flight_text(html: str) -> str:
    """The page's decoded RSC payload, chunks joined in order."""
    parts = []
    for m in _CHUNK_RE.finditer(html):
        try:
            parts.append(json.loads(f'"{m.group(1)}"'))
        except json.JSONDecodeError:
            continue
    return "".join(parts)


def records(html: str, type_name: str) -> list[dict]:
    """Every distinct `{"_id":…,"_type":type_name,…}` record on the page.

    The same record often appears several times (featured carousel, list, related
    links), with more or fewer fields; the fullest copy of each `_id` wins.
    """
    text = flight_text(html)
    decoder = json.JSONDecoder()
    start = re.compile(r'\{"_id":"[^"]*","_type":"' + re.escape(type_name) + '"')
    found: dict[str, dict] = {}
    for m in start.finditer(text):
        try:
            record, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        prev = found.get(record["_id"])
        if prev is None or len(record) > len(prev):
            found[record["_id"]] = record
    return list(found.values())
