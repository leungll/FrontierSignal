"""Decide whether a scheduled workflow run should send today's report.

GitHub delivers `schedule` events hours late (4 to 14 hours in late 2026), so the
workflows fire every hour and this gate picks the first event that lands at or after
the configured local hour. It skips when today's report already went out, or after
MAX_ATTEMPTS failed tries today (each failure already sent an alert).

Standard library only: it runs before `uv sync`. Inputs come from the environment:
RADAR_HOUR, RADAR_TZ, RADAR_WEEKDAY (optional, 1=Monday ... 7=Sunday), RADAR_STEP (the
step whose success means the report was handled), plus GitHub's own GITHUB_* variables.
Writes `due=true|false` to GITHUB_OUTPUT. Manual runs are always due.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

MAX_ATTEMPTS = 3


def decide(now: datetime, hour: int, weekday: int | None, results: list[str]) -> tuple[bool, str]:
    """(due, reason). `now` is local time; `results` are the conclusions today of the
    report step in earlier runs (success, failure, cancelled, ...)."""
    if weekday is not None and now.isoweekday() != weekday:
        return False, f"today is weekday {now.isoweekday()}, the report goes out on {weekday}"
    if now.hour < hour:
        return False, f"{now:%H:%M} is before {hour:02d}:00"
    if "success" in results:
        return False, "already sent today"
    if len(results) >= MAX_ATTEMPTS:
        return False, f"{len(results)} failed attempts today, waiting for tomorrow"
    return True, f"attempt {len(results) + 1} today"


def _get(url: str, token: str) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def step_results_since(since: datetime, step: str) -> list[str]:
    """Conclusions of `step` in this workflow's completed runs created since `since`."""
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    repo = os.environ["GITHUB_REPOSITORY"]
    token = os.environ["GITHUB_TOKEN"]
    run_id = int(os.environ["GITHUB_RUN_ID"])
    run = _get(f"{api}/repos/{repo}/actions/runs/{run_id}", token)
    created = since.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
    runs = _get(
        f"{api}/repos/{repo}/actions/workflows/{run['workflow_id']}/runs"
        f"?created=%3E%3D{created}&status=completed&per_page=100",
        token,
    )["workflow_runs"]
    results = []
    for other in runs:
        if other["id"] == run_id:
            continue
        for job in _get(other["jobs_url"], token)["jobs"]:
            for s in job.get("steps") or []:
                if s["name"] == step and s["conclusion"] not in (None, "skipped"):
                    results.append(s["conclusion"])
    return results


def main() -> int:
    tz = ZoneInfo(os.environ["RADAR_TZ"])
    hour = int(os.environ["RADAR_HOUR"])
    weekday = int(os.environ["RADAR_WEEKDAY"]) if os.environ.get("RADAR_WEEKDAY") else None
    now = datetime.now(tz)
    if os.environ.get("GITHUB_EVENT_NAME") != "schedule":
        due, reason = True, "manual run"
    else:
        due, reason = decide(now, hour, weekday, [])  # cheap checks first, no API calls
        if due:
            midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
            results = step_results_since(midnight, os.environ["RADAR_STEP"])
            due, reason = decide(now, hour, weekday, results)
    print(f"{'due' if due else 'skip'}: {reason} ({now:%Y-%m-%d %H:%M %Z})")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"due={'true' if due else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
