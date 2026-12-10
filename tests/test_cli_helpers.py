from typer.testing import CliRunner

import radar.cli
from radar.cli import (
    _layout_sample,
    _secret_prompt,
    _valid_timezone,
    _write_gate,
    app,
)
from radar.config import REPO_ROOT, settings


def test_write_gate_sets_values_in_workflow_copy(tmp_path, monkeypatch):
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    original = (REPO_ROOT / ".github" / "workflows" / "weekly.yml").read_text()
    (wf_dir / "weekly.yml").write_text(original)
    monkeypatch.setattr(radar.cli, "REPO_ROOT", tmp_path)

    assert _write_gate(
        "weekly.yml", {"RADAR_HOUR": "7", "RADAR_TZ": "Asia/Shanghai", "RADAR_WEEKDAY": "1"}
    )
    text = (wf_dir / "weekly.yml").read_text()
    assert 'RADAR_HOUR: "7"' in text
    assert 'RADAR_TZ: "Asia/Shanghai"' in text
    assert 'RADAR_WEEKDAY: "1"' in text
    assert text.count("- cron:") == original.count("- cron:")


def test_write_gate_leaves_file_alone_when_a_key_is_missing(tmp_path, monkeypatch):
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    original = (REPO_ROOT / ".github" / "workflows" / "daily.yml").read_text()
    (wf_dir / "daily.yml").write_text(original)
    monkeypatch.setattr(radar.cli, "REPO_ROOT", tmp_path)

    assert not _write_gate("daily.yml", {"RADAR_HOUR": "6", "RADAR_WEEKDAY": "3"})
    assert (wf_dir / "daily.yml").read_text() == original


def test_valid_timezone():
    assert _valid_timezone("America/Los_Angeles")
    assert _valid_timezone("UTC")
    assert not _valid_timezone("PST")
    assert not _valid_timezone("Mars/Olympus")
    assert not _valid_timezone("")


def test_workflows_fire_every_hour_behind_the_gate():
    import re

    for name in ("daily.yml", "weekly.yml"):
        text = (REPO_ROOT / ".github" / "workflows" / name).read_text()
        hours = sorted(int(h) for h in re.findall(r'- cron: "17 (\d+) \* \* \*"', text))
        assert hours == list(range(24)), name
        assert "needs.gate.outputs.due == 'true'" in text
        step = re.search(r'RADAR_STEP: "([^"]+)"', text).group(1)
        assert f"- name: {step}\n" in text, f"{name}: gate watches a step that does not exist"
        assert _valid_timezone(re.search(r'RADAR_TZ: "([^"]+)"', text).group(1))


def test_workflows_expose_every_provider_and_notifier_setting():
    required = {
        "LLM_PROVIDER",
        "FILTER_MODEL",
        "SUMMARY_MODEL",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "NOTIFIER",
        "LARK_WEBHOOK_URL",
        "LARK_WEBHOOK_SECRET",
        "SLACK_WEBHOOK_URL",
        "DISCORD_WEBHOOK_URL",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "LANGUAGE",
    }
    for name in ("daily.yml", "weekly.yml"):
        text = (REPO_ROOT / ".github" / "workflows" / name).read_text()
        assert all(f"{key}:" in text for key in required)


def test_preview_uses_temporary_database_and_restores_setting(monkeypatch):
    original = settings.db_path
    observed = []

    def fake_run(*, dry_run, verbose):
        observed.append((dry_run, verbose, settings.db_path))
        assert settings.db_path != original
        assert "frontier-signal-preview-" in str(settings.db_path)

    monkeypatch.setattr(radar.cli, "run", fake_run)
    result = CliRunner().invoke(app, ["preview"])

    assert result.exit_code == 0
    assert observed and observed[0][:2] == (True, False)
    assert settings.db_path == original


def test_secret_prompt_explains_hidden_input(monkeypatch):
    messages = []
    monkeypatch.setattr("typer.prompt", lambda *args, **kwargs: "secret-value")
    monkeypatch.setattr("typer.secho", lambda message, **kwargs: messages.append(message))
    value = _secret_prompt("API key")
    output = "\n".join(messages)
    assert value == "secret-value"
    assert "Input is hidden" in output
    assert "not displayed" in output
    assert "secret-value" not in output


def test_layout_sample_covers_open_and_collapsed_sections():
    report = _layout_sample("zh")
    assert len(report.p0) == 2
    assert len(report.p1) == 6
    assert report.stats.found == 131
    assert report.stats.reported == 8
    assert report.trend and report.reading


def test_layout_command_renders_console_sample():
    result = CliRunner().invoke(app, ["test-layout", "--channel", "console", "--language", "en"])
    assert result.exit_code == 0
    assert "Agentic Configuration Management" in result.output
    assert "Layout sample sent to console" in result.output


def test_weekly_layout_command_renders_console_sample_with_links():
    result = CliRunner().invoke(app, ["test-weekly", "--channel", "console", "--language", "zh"])
    assert result.exit_code == 0
    assert "Top 5 技术趋势" in result.output
    assert "https://example.com/frontier-signal/fragility" in result.output
    assert "Weekly layout sample sent to console" in result.output


class _DeadLLM:
    available = True

    def complete(self, *, system, user, model, max_tokens):
        raise RuntimeError("Error code: 401 - invalid x-api-key")


class _Recorder:
    def __init__(self):
        self.alerts = []

    def send_alert(self, message, *, language="zh"):
        self.alerts.append(message)


def test_dead_llm_sends_alert_and_exits_nonzero(monkeypatch):
    import pytest
    import typer

    notifier = _Recorder()
    monkeypatch.setattr(radar.cli, "get_notifier", lambda _settings: notifier)
    with pytest.raises(typer.Exit) as exc:
        radar.cli._check_llm(_DeadLLM(), dry_run=False)
    assert exc.value.exit_code == 1
    assert len(notifier.alerts) == 1
    assert "invalid x-api-key" in notifier.alerts[0]


def test_unconfigured_llm_is_not_probed(monkeypatch):
    class _Null:
        available = False

        def complete(self, **kwargs):
            raise AssertionError("must not be called")

    radar.cli._check_llm(_Null(), dry_run=False)
