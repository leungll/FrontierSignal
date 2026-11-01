"""New public repositories of a GitHub organization.

For labs that publish in places with no feed (DeepSeek posts on WeChat), a new
repo is the earliest machine-readable signal of a release: inference engines,
kernels, agent prototypes and model code all land as fresh repos under the org.
The LLM judge sorts real releases from internal plumbing downstream.

Configure with `kind: github_org` and the org page as `url`
(https://github.com/deepseek-ai). Unauthenticated: one API call per run is far
inside the 60/hour limit.
"""

from __future__ import annotations

from datetime import datetime
from urllib.parse import urlparse

import httpx

from radar.models import RawItem, Source
from radar.sources import FetchError

API = "https://api.github.com/orgs/{org}/repos"


def org_name(source: Source) -> str:
    return urlparse(str(source.url)).path.strip("/").split("/")[0]


def repo_items(repos: list[dict], source: Source, *, since: datetime) -> list[RawItem]:
    """Repos created since `since`; forks are someone else's work."""
    items = []
    for repo in repos:
        created = datetime.fromisoformat(repo["created_at"].replace("Z", "+00:00"))
        if repo.get("fork") or repo.get("private") or created < since:
            continue
        name = repo["name"]
        description = (repo.get("description") or "").strip()
        if not description or description.lower().startswith(name.lower()):
            title = description or name  # "DeepInfer: High-performance …" already names it
        else:
            title = f"{name}: {description}"
        items.append(
            RawItem(
                source_id=source.id,
                source_name=source.name,
                title=title,
                url=repo["html_url"],
                summary=description,
                published_at=created,
            )
        )
    return items


async def fetch(
    client: httpx.AsyncClient, source: Source, *, since: datetime, user_agent: str
) -> list[RawItem]:
    try:
        resp = await client.get(
            API.format(org=org_name(source)),
            params={"sort": "created", "direction": "desc", "per_page": 30},
            headers={"User-Agent": user_agent, "Accept": "application/vnd.github+json"},
        )
    except httpx.HTTPError as exc:
        raise FetchError(f"{type(exc).__name__}: {exc}") from exc
    if resp.status_code >= 400:
        raise FetchError(f"HTTP {resp.status_code}")
    return repo_items(resp.json(), source, since=since)
