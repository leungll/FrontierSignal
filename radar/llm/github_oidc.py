"""GitHub Actions identity token, which the Claude API exchanges for a short-lived one.

It lasts about 5 minutes and is accepted once, so it is requested again for every
exchange instead of being read from a file.
"""

from __future__ import annotations

import os
import time

import httpx

AUDIENCE = "https://api.anthropic.com"
ATTEMPTS = 3


def identity_token() -> str:
    url = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL")
    bearer = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN")
    if not url or not bearer:
        raise RuntimeError("no GitHub identity token: the job needs `id-token: write`")
    error = ""
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(2**attempt)
        try:
            resp = httpx.get(
                httpx.URL(url).copy_merge_params({"audience": AUDIENCE}),
                headers={"Authorization": f"Bearer {bearer}"},
                timeout=15,
            )
            resp.raise_for_status()
            return resp.json()["value"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            error = type(exc).__name__  # the message can hold the request URL
    raise RuntimeError(f"could not get a GitHub identity token: {error}")
