"""The LLM interface the pipeline depends on.

One method: `complete(system, user, model, max_tokens) -> str`. Every stage that
uses an LLM (relevance filter, item summaries, daily digest, weekly synthesis)
speaks only this. Providers live in sibling modules and are selected by config.

`NullClient` is the no-API-key fallback: it raises, and callers already treat an
LLM error as "fail open" (keyword ranking, feed summaries), so the pipeline still
produces a report without any provider configured.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMClient(Protocol):
    def complete(
        self, *, system: str, user: str, model: str, max_tokens: int
    ) -> str:
        """Return the model's text response. Raises on failure (callers fail open)."""
        ...

    @property
    def available(self) -> bool:
        """True if this client can actually make calls (has a key / endpoint)."""
        ...


class NullClient:
    """Used when no provider is configured. Never callable; forces fail-open paths."""

    available = False

    def complete(self, *, system: str, user: str, model: str, max_tokens: int) -> str:
        raise RuntimeError("no LLM provider configured")


def probe(client: LLMClient, model: str) -> None:
    """One tiny real call to prove the provider works before a run spends anything.

    Every stage fails open per call, so a revoked key, exhausted credit or a bad
    model name doesn't crash the run — it silently degrades it to keyword ranking
    and raw feed excerpts. Probing up front turns that into one clear error.
    Billing is per token produced, so the generous max_tokens only leaves room
    for default thinking; the reply itself is a word. Raises whatever the provider
    raises.
    """
    client.complete(system="Reply with: ok", user="ping", model=model, max_tokens=1024)
