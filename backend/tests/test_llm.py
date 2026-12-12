"""llm.run_json / llm.status against a stub `claude` executable (hermetic)."""

import json
import os
import threading
import time
from pathlib import Path

import pytest

from app import llm
from tests import stub_claude

SCHEMA = {
    "type": "object",
    "properties": {"removals": {"type": "array"}},
    "required": ["removals"],
}


@pytest.fixture
def stub(tmp_path, monkeypatch):
    stub_claude.clean_env(monkeypatch)
    exe = stub_claude.install(tmp_path)
    record = tmp_path / "calls.jsonl"
    monkeypatch.setenv("KITCUT_CLAUDE_BIN", str(exe))
    monkeypatch.setenv("KITCUT_STUB_RECORD", str(record))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-must-not-leak")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok-test-must-not-leak")
    monkeypatch.setattr(llm, "_status_cache", None)
    monkeypatch.setattr(llm, "_UNSUPPORTED", set())

    class Stub:
        path = exe

        @staticmethod
        def mode(m: str) -> None:
            monkeypatch.setenv("KITCUT_STUB_MODE", m)

        @staticmethod
        def calls() -> list[dict]:
            if not record.exists():
                return []
            return [json.loads(line) for line in record.read_text().splitlines()]

    return Stub


def _flag_value(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


class TestRunJson:
    def test_success_pure_request(self, stub, monkeypatch):
        stub.mode("ok")
        out_json = {"removals": [{"start": 1, "end": 2}]}
        monkeypatch.setenv("KITCUT_STUB_OUTPUT", json.dumps(out_json))
        res = llm.run_json("Do the task.", SCHEMA, system="SYS", input_text="DATA")
        assert res.data == out_json
        assert res.usage == {"input_tokens": 10, "output_tokens": 5}
        assert res.cost_usd == 0.01
        assert res.models == ["stub-model"]
        assert res.duration_s >= 0
        assert res.model_fallback is False

        (call,) = stub.calls()
        args = call["args"]
        assert args[0] == "-p"
        assert _flag_value(args, "--output-format") == "json"
        assert json.loads(_flag_value(args, "--json-schema")) == SCHEMA
        assert _flag_value(args, "--tools") == ""
        assert _flag_value(args, "--system-prompt") == "SYS"
        assert _flag_value(args, "--setting-sources") == "user"
        assert _flag_value(args, "--permission-prompts") == "none"
        for flag in ("--strict-mcp-config", "--safe-mode", "--no-session-persistence",
                     "--disable-slash-commands"):
            assert flag in args
        assert "--model" not in args  # unset → the user's own default
        assert "--bare" not in args  # bare mode would ignore the subscription login
        # prompt and data arrive on stdin, nothing on the command line
        assert call["stdin"] == "Do the task.\n\nDATA"
        assert "Do the task." not in args and "DATA" not in args
        # API keys are stripped: the subscription login is used
        assert "ANTHROPIC_API_KEY" not in call["anthropic_env"]
        assert "ANTHROPIC_AUTH_TOKEN" not in call["anthropic_env"]
        # runs in an empty temp dir that is cleaned up afterwards
        assert call["cwd_files"] == []
        assert "kitcut-claude-" in call["cwd"]
        assert not Path(call["cwd"]).exists()

    def test_api_key_opt_in(self, stub, monkeypatch):
        stub.mode("ok")
        monkeypatch.setenv("KITCUT_CLAUDE_USE_API_KEY", "1")
        llm.run_json("p", SCHEMA)
        (call,) = stub.calls()
        assert "ANTHROPIC_API_KEY" in call["anthropic_env"]
        assert "ANTHROPIC_AUTH_TOKEN" in call["anthropic_env"]

    def test_configured_model_is_passed(self, stub, monkeypatch):
        stub.mode("ok")
        monkeypatch.setenv("KITCUT_CLAUDE_MODEL", "some-alias")
        res = llm.run_json("p", SCHEMA)
        (call,) = stub.calls()
        assert _flag_value(call["args"], "--model") == "some-alias"
        assert res.model_requested == "some-alias" and not res.model_fallback

    def test_rejected_model_retried_once_without_flag(self, stub, monkeypatch):
        stub.mode("model_reject")
        monkeypatch.setenv("KITCUT_CLAUDE_MODEL", "no-such-model")
        res = llm.run_json("p", SCHEMA)
        first, second = stub.calls()
        assert "--model" in first["args"]
        assert "--model" not in second["args"]
        assert res.data == {"removals": []}
        assert res.model_fallback is True
        assert res.model_requested == "no-such-model"

    def test_missing_structured_output(self, stub):
        stub.mode("no_structured")
        with pytest.raises(llm.LLMFailed, match="structured output"):
            llm.run_json("p", SCHEMA)

    def test_is_error_with_exit_zero_not_logged_in(self, stub):
        stub.mode("is_error0")
        with pytest.raises(llm.LLMUnavailable, match="not signed in"):
            llm.run_json("p", SCHEMA)

    def test_is_error_with_exit_zero_other(self, stub):
        stub.mode("api_error0")
        with pytest.raises(llm.LLMFailed, match="500") as ei:
            llm.run_json("p", SCHEMA)
        assert not isinstance(ei.value, llm.LLMUnavailable)

    def test_nonzero_exit(self, stub):
        stub.mode("exit1")
        with pytest.raises(llm.LLMFailed, match="something broke badly"):
            llm.run_json("p", SCHEMA)

    def test_garbage_stdout(self, stub):
        stub.mode("garbage")
        with pytest.raises(llm.LLMFailed, match="could not read"):
            llm.run_json("p", SCHEMA)

    def test_timeout_kills_the_process(self, stub):
        stub.mode("hang")
        t0 = time.monotonic()
        with pytest.raises(llm.LLMFailed, match="within 1 s"):
            llm.run_json("p", SCHEMA, timeout_s=1)
        assert time.monotonic() - t0 < 10
        (call,) = stub.calls()
        with pytest.raises(ProcessLookupError):
            os.kill(call["pid"], 0)

    def test_cancel_stops_the_process(self, stub):
        stub.mode("hang")
        t0 = time.monotonic()
        with pytest.raises(llm.LLMCancelled):
            llm.run_json("p", SCHEMA, is_cancelled=lambda: time.monotonic() - t0 > 0.3)
        assert time.monotonic() - t0 < 10

    def test_cli_not_found(self, stub, monkeypatch, tmp_path):
        monkeypatch.setenv("KITCUT_CLAUDE_BIN", str(tmp_path / "nope" / "claude"))
        with pytest.raises(llm.LLMUnavailable, match="KITCUT_CLAUDE_BIN"):
            llm.run_json("p", SCHEMA)

    def test_disabled(self, stub, monkeypatch):
        stub.mode("ok")
        monkeypatch.setenv("KITCUT_LLM", "off")
        with pytest.raises(llm.LLMUnavailable, match="KITCUT_LLM=off"):
            llm.run_json("p", SCHEMA)
        assert stub.calls() == []

    def test_at_most_two_calls_in_flight(self, stub, monkeypatch, tmp_path):
        stub.mode("slow")
        events = tmp_path / "events.txt"
        monkeypatch.setenv("KITCUT_STUB_EVENTS", str(events))
        monkeypatch.setenv("KITCUT_STUB_SLEEP", "0.4")
        errors: list[Exception] = []

        def call() -> None:
            try:
                llm.run_json("p", SCHEMA)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=call) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert not errors
        timeline = sorted(
            (float(ts), 1 if kind == "start" else -1)
            for kind, ts in (line.split() for line in events.read_text().splitlines())
        )
        level = peak = 0
        for _, delta in timeline:
            level += delta
            peak = max(peak, level)
        assert len(timeline) == 10
        assert peak <= llm.MAX_CONCURRENT


class TestCliVersions:
    """Older/newer CLIs: optional flags are dropped, required ones mean update."""

    def test_unknown_optional_flags_are_dropped_and_remembered(
        self, stub, monkeypatch, caplog
    ):
        stub.mode("ok")
        monkeypatch.setenv("KITCUT_STUB_UNKNOWN_FLAGS", "--safe-mode,--disable-slash-commands")
        monkeypatch.setenv("KITCUT_STUB_BAD_VALUE_FLAGS", "--permission-prompts")
        monkeypatch.setenv("KITCUT_STUB_OUTPUT", json.dumps({"removals": []}))
        with caplog.at_level("WARNING", logger="kitcut.llm"):
            res = llm.run_json("p", SCHEMA, system="SYS")
            assert res.data == {"removals": []}
            calls = stub.calls()
            assert len(calls) == 4  # three refusals, then success
            final = calls[-1]["args"]
            for gone in ("--safe-mode", "--disable-slash-commands", "--permission-prompts"):
                assert gone not in final
            for kept in ("--strict-mcp-config", "--setting-sources", "--no-session-persistence",
                         "--tools", "--json-schema", "--system-prompt"):
                assert kept in final
            # remembered for the life of the process: the next call goes straight through
            llm.run_json("p", SCHEMA, system="SYS")
            assert len(stub.calls()) == 5
        warned = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warned) == 3  # once per flag
        assert sorted(llm.unsupported_flags()) == [
            "--disable-slash-commands", "--permission-prompts", "--safe-mode",
        ]
        assert llm.status(refresh=True)["unsupported_flags"] == llm.unsupported_flags()

    def test_missing_system_prompt_flag_moves_instructions_to_stdin(self, stub, monkeypatch):
        stub.mode("ok")
        monkeypatch.setenv("KITCUT_STUB_UNKNOWN_FLAGS", "--system-prompt")
        llm.run_json("Task.", SCHEMA, system="RULES", input_text="DATA")
        last = stub.calls()[-1]
        assert "--system-prompt" not in last["args"]
        assert last["stdin"] == "RULES\n\nTask.\n\nDATA"

    @pytest.mark.parametrize("flag", ["--tools", "--json-schema", "--output-format", "-p"])
    def test_refused_required_flag_asks_for_an_update(self, stub, monkeypatch, flag):
        stub.mode("ok")
        monkeypatch.setenv("KITCUT_STUB_UNKNOWN_FLAGS", flag)
        # a configured model must not turn the refusal into a model fallback
        monkeypatch.setenv("KITCUT_CLAUDE_MODEL", "some-model")
        with pytest.raises(llm.LLMUnavailable, match="claude update") as ei:
            llm.run_json("p", SCHEMA)
        assert "not signed in" not in str(ei.value)
        assert len(stub.calls()) == 1  # no retry, with or without --model
        assert llm.unsupported_flags() == []

    def test_refused_model_option_value_is_not_a_login_problem(self, stub, monkeypatch):
        stub.mode("ok")
        monkeypatch.setenv("KITCUT_CLAUDE_MODEL", "some-model")
        monkeypatch.setenv("KITCUT_STUB_BAD_VALUE_FLAGS", "--model")
        res = llm.run_json("p", SCHEMA)
        first, second = stub.calls()
        assert "--model" in first["args"] and "--model" not in second["args"]
        assert res.model_fallback is True and res.model_requested == "some-model"


class TestStatus:
    def test_reports_cli_and_login_without_account_details(self, stub):
        info = llm.status(refresh=True)
        assert info["found"] is True
        assert info["bin"] == str(stub.path)
        assert info["version"] == "9.9.9 (Claude Code)"
        assert info["logged_in"] is True
        assert info["auth_method"] == "claude.ai"
        assert info["available"] is True
        assert info["billing"] == "subscription"
        dumped = json.dumps(info)
        for secret in ("someone@example.com", "Secret Org", "org-123", "sk-test"):
            assert secret not in dumped

    def test_not_logged_in(self, stub, monkeypatch):
        monkeypatch.setenv("KITCUT_STUB_AUTH", json.dumps({"loggedIn": False}))
        info = llm.status(refresh=True)
        assert info["logged_in"] is False
        assert info["available"] is False
        assert "/login" in info["message"]

    def test_not_installed(self, stub, monkeypatch, tmp_path):
        monkeypatch.setenv("KITCUT_CLAUDE_BIN", str(tmp_path / "missing"))
        info = llm.status(refresh=True)
        assert info["found"] is False and info["available"] is False
        assert "not installed" in info["message"]

    def test_disabled(self, stub, monkeypatch):
        monkeypatch.setenv("KITCUT_LLM", "off")
        info = llm.status(refresh=True)
        assert info["enabled"] is False and info["available"] is False

    def test_api_key_billing_is_reported(self, stub, monkeypatch):
        monkeypatch.setenv("KITCUT_CLAUDE_USE_API_KEY", "1")
        info = llm.status(refresh=True)
        assert info["billing"] == "api_key"
        assert "billed to the API" in info["message"]
