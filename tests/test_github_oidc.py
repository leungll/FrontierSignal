"""Keyless Claude sign-in: GitHub identity token -> Anthropic access token -> API call."""

import json

import httpx
import pytest
from anthropic import Anthropic
from anthropic.lib.credentials import WorkloadIdentityCredentials

from radar.config import Settings
from radar.llm import get_client, github_oidc
from radar.llm.anthropic import AnthropicClient


@pytest.fixture
def github(monkeypatch):
    state = {"calls": [], "fail": 0}

    def get(url, headers, timeout):
        state["calls"].append(str(url))
        assert headers["Authorization"] == "Bearer runner"
        request = httpx.Request("GET", url)
        if state["fail"]:
            state["fail"] -= 1
            return httpx.Response(503, request=request)
        return httpx.Response(200, json={"value": f"jwt{len(state['calls'])}"}, request=request)

    monkeypatch.setenv("ACTIONS_ID_TOKEN_REQUEST_URL", "https://gh.test/token?api-version=2.0")
    monkeypatch.setenv("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "runner")
    monkeypatch.setattr(github_oidc.httpx, "get", get)
    monkeypatch.setattr(github_oidc.time, "sleep", lambda _s: None)
    return state


def test_factory_prefers_federation_over_the_key():
    ids = dict(anthropic_federation_rule_id="fdrl_x", anthropic_organization_id="org")
    base = dict(_env_file=None, llm_provider="anthropic")
    both = get_client(Settings(**base, anthropic_api_key="sk-x", **ids))
    assert both.available and both._sdk().api_key is None
    keyless = get_client(Settings(**base, anthropic_api_key="", **ids))
    assert keyless.available
    # A rule alone is not enough, so the key is still used.
    half = Settings(**base, anthropic_api_key="sk-x", anthropic_federation_rule_id="fdrl_x")
    assert get_client(half)._sdk().api_key == "sk-x"


def test_identity_token_keeps_the_url_query_and_retries(github):
    github["fail"] = 2
    assert github_oidc.identity_token() == "jwt3"
    assert "api-version=2.0" in github["calls"][0] and "audience=https" in github["calls"][0]


def test_identity_token_needs_the_permission(monkeypatch):
    monkeypatch.delenv("ACTIONS_ID_TOKEN_REQUEST_URL", raising=False)
    with pytest.raises(RuntimeError, match="id-token"):
        github_oidc.identity_token()


def test_signs_in_with_a_new_identity_token_on_each_refresh(github, monkeypatch):
    # The secret may still be set while federation is on; it must not be sent.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-old")
    assertions = []

    def exchange(request):
        assertions.append(json.loads(request.content)["assertion"])
        # Already inside the refresh window, so the next call signs in again.
        return httpx.Response(200, json={"access_token": "sk-ant-oat01-x", "expires_in": 1})

    def api(request):
        assert request.headers["authorization"] == "Bearer sk-ant-oat01-x"
        assert "x-api-key" not in request.headers
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        return httpx.Response(200, json=body)

    creds = WorkloadIdentityCredentials(
        identity_token_provider=github_oidc.identity_token,
        federation_rule_id="fdrl_x",
        organization_id="org",
        http_client=httpx.Client(transport=httpx.MockTransport(exchange)),
    )
    c = AnthropicClient(credentials=creds)
    c._client = Anthropic(
        credentials=creds,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(api)),
    )
    for _ in range(2):
        assert c.complete(system="s", user="u", model="m", max_tokens=10) == "ok"
    assert assertions == ["jwt1", "jwt2"]
