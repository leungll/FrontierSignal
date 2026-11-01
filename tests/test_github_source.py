from datetime import UTC, datetime

from radar.models import Source
from radar.sources.github import org_name, repo_items

_SOURCE = Source(
    id="deepseek", name="DeepSeek", url="https://github.com/deepseek-ai", kind="github_org"
)


def _repo(name, created, description=None, fork=False):
    return {
        "name": name,
        "html_url": f"https://github.com/deepseek-ai/{name}",
        "description": description,
        "created_at": created,
        "fork": fork,
        "private": False,
    }


def test_org_name_from_org_page_url():
    assert org_name(_SOURCE) == "deepseek-ai"


def test_repo_items_keep_new_own_repos_only():
    repos = [
        _repo("dsh-superagent-prototype", "2026-10-31T09:32:46Z",
              "Towards a More Autonomous Agent System"),
        _repo("vllm", "2026-10-30T00:00:00Z", "A fork", fork=True),
        _repo("DeepInfer", "2026-10-30T07:47:23Z", "DeepInfer: Inference framework"),
        _repo("DeepGEMM", "2026-10-16T07:47:23Z", "Matmul kernels"),
    ]
    items = repo_items(repos, _SOURCE, since=datetime(2026, 10, 30, tzinfo=UTC))
    assert [(i.title, i.url, i.summary) for i in items] == [
        (
            "dsh-superagent-prototype: Towards a More Autonomous Agent System",
            "https://github.com/deepseek-ai/dsh-superagent-prototype",
            "Towards a More Autonomous Agent System",
        ),
        (
            "DeepInfer: Inference framework",
            "https://github.com/deepseek-ai/DeepInfer",
            "DeepInfer: Inference framework",
        ),
    ]
