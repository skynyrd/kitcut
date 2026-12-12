"""Text-in / JSON-out calls to Claude through the local Claude Code CLI.

kitcut never talks to the Anthropic API directly. It runs the user's own
`claude` command in print mode (`claude -p`), so the request draws from the
Claude plan the user is signed in with in Claude Code: no API key needed.

Each call is made as a pure request: no tools, no MCP servers, no hooks,
skills, plugins or CLAUDE.md, no project settings, nothing that can prompt,
no saved session, and it runs in a fresh empty temp directory. The prompt goes
in on stdin; the answer comes back as one JSON envelope whose
`structured_output` field holds the result validated against a JSON Schema.

Only `-p`, `--output-format json`, `--json-schema` and `--tools ""` are
required. The other (hardening) flags are dropped, once per process, when the
installed CLI version does not know them; a CLI that refuses a required flag
must be updated (`claude update`).

Configuration (environment variables):

    KITCUT_CLAUDE_BIN          Path to the `claude` executable. Default: `claude`
                               on the PATH (common install locations are also
                               tried when the PATH lacks it).
    KITCUT_CLAUDE_MODEL        Optional model name or alias passed as --model.
                               Unset: no --model flag, so the user's own Claude
                               Code default applies. If the configured model is
                               rejected, the call is retried once without it.
    KITCUT_CLAUDE_USE_API_KEY  Set to 1 to let ANTHROPIC_API_KEY /
                               ANTHROPIC_AUTH_TOKEN through to the CLI (API
                               billing). By default both are removed from the
                               child environment so the subscription login is
                               used.
    KITCUT_LLM                 Set to `off` to disable model calls entirely
                               (callers fall back to their non-model path).

At most two calls run at once (process-wide). Prompt contents are never
logged at info level.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("kitcut.llm")

MAX_CONCURRENT = 2
_SEM = threading.BoundedSemaphore(MAX_CONCURRENT)

# Removed from the child environment unless KITCUT_CLAUDE_USE_API_KEY=1: when
# either is set, `claude -p` bills the API instead of the subscription login.
API_KEY_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")

# Where installers put the CLI, for when the backend's PATH lacks it.
_FALLBACK_BIN_PATHS = (
    "~/.local/bin/claude",
    "~/.claude/local/claude",
    "/opt/homebrew/bin/claude",
    "/usr/local/bin/claude",
)

_LOGIN_HINT = (
    "Open a terminal, run `claude`, and sign in with your Claude account "
    "(type /login inside Claude Code)."
)


class LLMError(Exception):
    """Base class; `str(exc)` is a message a user can act on."""


class LLMUnavailable(LLMError):
    """The CLI is not installed, not signed in, or model calls are disabled."""


class LLMFailed(LLMError):
    """The CLI ran but the call failed, timed out or returned nothing valid."""


class LLMCancelled(LLMFailed):
    """The caller cancelled the call; the child process was stopped."""


@dataclass
class LLMResult:
    data: Any  # the validated structured output (usually a dict)
    usage: dict = field(default_factory=dict)
    cost_usd: float | None = None  # client-side estimate reported by the CLI
    duration_s: float = 0.0  # wall time of the CLI run
    models: list[str] = field(default_factory=list)  # as reported in the envelope
    session_id: str | None = None
    num_turns: int | None = None
    model_requested: str | None = None  # the --model value used, if any
    model_fallback: bool = False  # True: configured model rejected, ran without it


# ---- configuration -----------------------------------------------------------


def enabled() -> bool:
    return os.environ.get("KITCUT_LLM", "").strip().lower() not in (
        "off", "0", "false", "no", "disabled",
    )


def configured_model() -> str | None:
    m = os.environ.get("KITCUT_CLAUDE_MODEL", "").strip()
    return m or None


def _api_key_opt_in() -> bool:
    return os.environ.get("KITCUT_CLAUDE_USE_API_KEY", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def find_cli() -> str | None:
    """Resolve the CLI path (KITCUT_CLAUDE_BIN, else `claude` on PATH, else a
    few common install locations). None when not found."""
    configured = os.environ.get("KITCUT_CLAUDE_BIN", "").strip()
    if configured:
        p = Path(configured).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        return shutil.which(configured)
    found = shutil.which("claude")
    if found:
        return found
    for cand in _FALLBACK_BIN_PATHS:
        p = Path(cand).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def problem() -> str | None:
    """Why Claude cannot be asked at all, found without running anything
    (turned off, not installed), or None. `status()` starts the CLI to find
    out more; this is for deciding whether to try."""
    if not enabled():
        return "Claude is turned off for kitcut (KITCUT_LLM=off)"
    if find_cli() is None:
        return "Claude Code is not installed (no `claude` command found)"
    return None


def child_env() -> dict[str, str]:
    """Environment for the CLI: ours, minus API-key variables unless opted in."""
    env = dict(os.environ)
    if not _api_key_opt_in():
        for k in API_KEY_VARS:
            env.pop(k, None)
    return env


def _require_cli() -> str:
    if not enabled():
        raise LLMUnavailable(
            "Claude is turned off for kitcut (KITCUT_LLM=off). Unset it to enable."
        )
    exe = find_cli()
    if exe is None:
        configured = os.environ.get("KITCUT_CLAUDE_BIN", "").strip()
        if configured:
            raise LLMUnavailable(
                f"KITCUT_CLAUDE_BIN points to {configured!r}, which is not an "
                "executable. Fix the path or unset the variable."
            )
        raise LLMUnavailable(
            "Claude Code is not installed (no `claude` command found). Install "
            "Claude Code, sign in, then try again, or set KITCUT_CLAUDE_BIN to "
            "its path."
        )
    return exe


# Flags a request cannot do without. A CLI that refuses one is too old (or too
# new) for kitcut and must be updated.
REQUIRED_FLAGS = ("-p", "--output-format", "--json-schema", "--tools")

# Hardening flags, as (flag, value). A CLI version that refuses one is retried
# without it; the refusal is remembered for the life of the process.
OPTIONAL_FLAGS: tuple[tuple[str, str | None], ...] = (
    ("--strict-mcp-config", None),  # no MCP servers (none given via --mcp-config)
    ("--setting-sources", "user"),  # skip project/local settings, keep the user's model
    ("--safe-mode", None),  # no CLAUDE.md, hooks, skills, plugins, agents, styles
    ("--disable-slash-commands", None),  # prompt text can never trigger a command
    ("--permission-prompts", "none"),  # nothing can wait on a permission prompt
    ("--no-session-persistence", None),  # nothing saved to resume
)
_OPTIONAL_NAMES = frozenset(f for f, _ in OPTIONAL_FLAGS)

# Flags this CLI refused (optional ones, and --system-prompt, whose text then
# goes in on stdin instead). Process-wide, so each refusal costs one retry.
_UNSUPPORTED: set[str] = set()
_UNSUPPORTED_LOCK = threading.Lock()


def build_command(
    exe: str,
    schema: dict,
    *,
    system: str | None,
    model: str | None,
    skip: frozenset[str] | set[str] = frozenset(),
) -> list[str]:
    """The CLI invocation for one pure text-in / JSON-out request, minus the
    optional flags in `skip`."""
    cmd = [
        exe,
        "-p",  # non-interactive print mode; the prompt is read from stdin
        "--output-format", "json",  # one JSON envelope on stdout
        "--json-schema", json.dumps(schema, ensure_ascii=False),
        "--tools", "",  # no built-in tools
    ]
    for flag, value in OPTIONAL_FLAGS:
        if flag not in skip:
            cmd += [flag] if value is None else [flag, value]
    if system and "--system-prompt" not in skip:
        cmd += ["--system-prompt", system]
    if model:
        cmd += ["--model", model]
    return cmd


def unsupported_flags() -> list[str]:
    with _UNSUPPORTED_LOCK:
        return sorted(_UNSUPPORTED)


def _remember_unsupported(flag: str, message: str) -> None:
    with _UNSUPPORTED_LOCK:
        if flag in _UNSUPPORTED:
            return
        _UNSUPPORTED.add(flag)
    log.warning(
        "this Claude Code version refuses %s (%s); kitcut continues without it",
        flag,
        _short(message, 160),
    )


# ---- argument-parse refusals ---------------------------------------------------

# The CLI's option parser prints one "error: ..." line and exits non-zero
# before any request is made.
_ARG_ERROR_LINE = re.compile(r"^error: (?P<msg>.+)$", re.MULTILINE)
_ARG_ERROR_KIND = re.compile(
    r"^(unknown option|option '[^']*' argument|missing required argument|"
    r"too many arguments|unknown command)",
    re.IGNORECASE,
)
_ARG_ERROR_FLAG = re.compile(r"option '(?P<flag>--?[A-Za-z][\w-]*)")


class _ArgRejected(Exception):
    """Internal: the CLI refused its command line (never escapes run_json)."""

    def __init__(self, flag: str | None, message: str) -> None:
        super().__init__(message)
        self.flag = flag
        self.message = message


def _arg_rejection(code: int, stdout: str, stderr: str) -> _ArgRejected | None:
    if code == 0 or _parse_envelope(stdout) is not None:
        return None
    m = _ARG_ERROR_LINE.search(stderr or "")
    if m is None or not _ARG_ERROR_KIND.search(m.group("msg")):
        return None
    f = _ARG_ERROR_FLAG.search(m.group("msg"))
    return _ArgRejected(f.group("flag") if f else None, m.group(0).strip())


# ---- envelope classification -------------------------------------------------

_AUTH_PATTERNS = re.compile(
    r"not logged in|please run /login|/login|invalid api key|"
    r"authentication[_ ](error|failed)|unauthori[sz]ed|oauth token (has )?(expired|revoked)|"
    r"invalid bearer token",
    re.IGNORECASE,
)
_MODEL_PATTERNS = re.compile(
    r"unrecognized_model|issue with the selected model|"
    r"model\b.{0,120}\b(not found|does not exist|may not exist|not available|"
    r"not supported|invalid|not have access|no access)|"
    r"(invalid|unknown|unsupported) model",
    re.IGNORECASE | re.DOTALL,
)
_LIMIT_PATTERNS = re.compile(
    r"usage limit|limit reached|rate limit|too many requests|\b429\b|overloaded|"
    r"credit balance",
    re.IGNORECASE,
)


def _looks_like_auth_failure(text: str, status: Any = None) -> bool:
    return status in (401, 403) or bool(_AUTH_PATTERNS.search(text or ""))


def _looks_like_model_rejected(text: str, status: Any = None) -> bool:
    if _MODEL_PATTERNS.search(text or ""):
        return True
    return status in (400, 404) and "model" in (text or "").lower()


def _short(text: str, n: int = 300) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _parse_envelope(stdout: str) -> dict | None:
    s = (stdout or "").strip()
    if not s:
        return None
    try:
        env = json.loads(s)
    except json.JSONDecodeError:
        # tolerate stray lines before the envelope: take the last JSON line
        env = None
        for line in reversed(s.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    env = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
    return env if isinstance(env, dict) else None


# ---- process handling ---------------------------------------------------------


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001 - already gone / no process group
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
    try:
        proc.communicate(timeout=5)
    except Exception:  # noqa: BLE001
        pass


def _run_process(
    cmd: list[str],
    stdin_text: str,
    *,
    timeout_s: float,
    is_cancelled: Callable[[], bool] | None,
) -> tuple[int, str, str, float]:
    """Run the CLI in an empty temp dir; returns (code, stdout, stderr, secs).
    Polls `is_cancelled` about once a second and kills the process group on
    cancel or timeout."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="kitcut-claude-") as cwd:
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=child_env(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,  # own process group: kill takes children too
            )
        except FileNotFoundError as exc:
            raise LLMUnavailable(
                f"Could not start Claude Code ({cmd[0]}): {exc}. Is it installed?"
            ) from exc
        except PermissionError as exc:
            raise LLMUnavailable(
                f"Claude Code at {cmd[0]} is not executable: {exc}"
            ) from exc

        deadline = t0 + timeout_s
        pending_input: str | None = stdin_text
        while True:
            remaining = deadline - time.monotonic()
            try:
                out, err = proc.communicate(
                    input=pending_input, timeout=max(0.05, min(1.0, remaining))
                )
                break
            except subprocess.TimeoutExpired:
                pending_input = None  # already handed over; never resend
                if is_cancelled is not None and is_cancelled():
                    _kill(proc)
                    raise LLMCancelled("Claude call cancelled.")
                if time.monotonic() >= deadline:
                    _kill(proc)
                    raise LLMFailed(
                        f"Claude did not answer within {int(timeout_s)} s and was "
                        "stopped. Try again, or analyse fewer clips at once."
                    )
        return proc.returncode, out or "", err or "", time.monotonic() - t0


def _acquire(is_cancelled: Callable[[], bool] | None, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while not _SEM.acquire(timeout=0.5):
        if is_cancelled is not None and is_cancelled():
            raise LLMCancelled("Claude call cancelled.")
        if time.monotonic() >= deadline:
            raise LLMFailed("Timed out waiting for another Claude call to finish.")


# ---- public API ---------------------------------------------------------------


def run_json(
    prompt: str,
    schema: dict,
    *,
    system: str | None = None,
    input_text: str | None = None,
    model: str | None = None,
    timeout_s: float = 600,
    is_cancelled: Callable[[], bool] | None = None,
) -> LLMResult:
    """Ask Claude for JSON matching `schema`.

    `prompt` (the task) and `input_text` (long data, if any) are sent together
    on stdin; `system` replaces Claude Code's default system prompt. `model`
    overrides KITCUT_CLAUDE_MODEL; when neither is set no --model flag is
    passed. Raises LLMUnavailable / LLMFailed (LLMCancelled when cancelled).
    """
    exe = _require_cli()
    model = model or configured_model()
    requested = model
    fallback = False
    stdin_text = prompt if not input_text else f"{prompt.rstrip()}\n\n{input_text}"

    if is_cancelled is not None and is_cancelled():
        raise LLMCancelled("Claude call cancelled.")
    _acquire(is_cancelled, timeout_s)
    try:
        skip = set(unsupported_flags())
        for _ in range(len(OPTIONAL_FLAGS) + 3):
            text = stdin_text
            if system and "--system-prompt" in skip:  # this CLI lacks the flag
                text = f"{system.rstrip()}\n\n{stdin_text}"
            try:
                result = _run_once(
                    exe, schema, system, model, text, timeout_s, is_cancelled, skip
                )
            except _ArgRejected as rej:
                flag = rej.flag
                if flag is not None and flag not in skip and (
                    flag in _OPTIONAL_NAMES or flag == "--system-prompt"
                ):
                    skip.add(flag)
                    _remember_unsupported(flag, rej.message)
                    continue
                if flag == "--model" and model:
                    log.warning("claude refused --model (%s); retrying without it", rej.message)
                    model, fallback = None, True
                    continue
                raise LLMUnavailable(
                    "This version of Claude Code does not accept an option kitcut "
                    f"needs ({_short(rej.message, 160)}). Update it with "
                    "`claude update` and try again."
                ) from None
            if isinstance(result, str):
                # the configured model was rejected: retry once with the user's default
                log.warning("claude rejected model %r; retrying without --model", model)
                model, fallback = None, True
                continue
            result.model_requested = requested
            result.model_fallback = fallback
            return result
        raise LLMFailed("Claude Code kept refusing kitcut's command line.")
    finally:
        _SEM.release()


def _run_once(
    exe: str,
    schema: dict,
    system: str | None,
    model: str | None,
    stdin_text: str,
    timeout_s: float,
    is_cancelled: Callable[[], bool] | None,
    skip: set[str],
) -> LLMResult | str:
    """One CLI run. Returns the result, or (only when `model` was given and
    rejected) the rejection message so the caller can retry without it.
    Raises _ArgRejected when the CLI refused its command line."""
    cmd = build_command(exe, schema, system=system, model=model, skip=skip)
    log.info(
        "claude call: %d chars in%s", len(stdin_text), f", model={model}" if model else ""
    )
    code, out, err, secs = _run_process(
        cmd, stdin_text, timeout_s=timeout_s, is_cancelled=is_cancelled
    )
    # checked first: a refused option must never read as a model or login problem
    rejected = _arg_rejection(code, out, err)
    if rejected is not None:
        raise rejected
    env = _parse_envelope(out)

    if env is None:
        text = f"{err}\n{out}"
        if model and _looks_like_model_rejected(text):
            return _short(text)
        if _looks_like_auth_failure(text):
            raise LLMUnavailable(f"Claude Code is not signed in. {_LOGIN_HINT}")
        if code != 0:
            raise LLMFailed(
                f"Claude Code exited with code {code}: {_short(err or out) or 'no output'}"
            )
        raise LLMFailed(
            "Claude Code returned output kitcut could not read "
            f"({_short(out, 120) or 'empty'}). Is KITCUT_CLAUDE_BIN a Claude Code CLI?"
        )

    message = str(env.get("result") or "")
    status = env.get("api_error_status")
    if env.get("is_error") or code != 0:
        text = f"{message}\n{err}"
        if model and _looks_like_model_rejected(text, status):
            return _short(message or err)
        if _looks_like_auth_failure(text, status):
            raise LLMUnavailable(
                f"Claude Code is not signed in ({_short(message, 160)}). {_LOGIN_HINT}"
            )
        if _LIMIT_PATTERNS.search(text):
            raise LLMFailed(
                f"Claude is busy or your plan's usage limit is reached: "
                f"{_short(message or err, 200)}. Try again later."
            )
        detail = _short(message or err) or f"subtype {env.get('subtype')!r}"
        raise LLMFailed(f"Claude call failed (exit {code}): {detail}")

    if "structured_output" not in env or env.get("structured_output") is None:
        raise LLMFailed(
            "Claude answered without valid structured output "
            f"(subtype {env.get('subtype')!r}). Try again."
        )

    usage = env.get("usage") if isinstance(env.get("usage"), dict) else {}
    model_usage = env.get("modelUsage")
    cost = env.get("total_cost_usd")
    res = LLMResult(
        data=env["structured_output"],
        usage=usage,
        cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
        duration_s=round(secs, 2),
        models=sorted(model_usage) if isinstance(model_usage, dict) else [],
        session_id=env.get("session_id"),
        num_turns=env.get("num_turns"),
        model_requested=model,
    )
    log.info(
        "claude call done in %.1fs (in=%s out=%s tokens, est. $%s)",
        secs,
        usage.get("input_tokens"),
        usage.get("output_tokens"),
        res.cost_usd,
    )
    return res


_STATUS_TTL_S = 30.0
_status_cache: tuple[float, dict] | None = None
_status_lock = threading.Lock()


def status(refresh: bool = False) -> dict:
    """Whether Claude can be used: CLI found, its version, and whether it looks
    signed in (from `claude auth status`). Never includes account details."""
    global _status_cache
    with _status_lock:
        now = time.monotonic()
        if not refresh and _status_cache and now - _status_cache[0] < _STATUS_TTL_S:
            return dict(_status_cache[1])
        info = _probe_status()
        _status_cache = (now, info)
        return dict(info)


def _probe_status() -> dict:
    api_key_billing = _api_key_opt_in() and any(os.environ.get(k) for k in API_KEY_VARS)
    info: dict[str, Any] = {
        "enabled": enabled(),
        "found": False,
        "bin": None,
        "version": None,
        "logged_in": None,
        "auth_method": None,
        "api_provider": None,
        "billing": "api_key" if api_key_billing else "subscription",
        "model": configured_model(),
        "unsupported_flags": unsupported_flags(),
        "available": False,
        "message": None,
    }
    exe = find_cli()
    info["found"] = exe is not None
    info["bin"] = exe
    if not info["enabled"]:
        info["message"] = "Claude is turned off for kitcut (KITCUT_LLM=off)."
        return info
    if exe is None:
        info["message"] = (
            "Claude Code is not installed (no `claude` command found). Install "
            "it and sign in, or set KITCUT_CLAUDE_BIN."
        )
        return info

    def run(args: list[str], timeout: float) -> tuple[int, str, str]:
        with tempfile.TemporaryDirectory(prefix="kitcut-claude-") as cwd:
            p = subprocess.run(
                [exe, *args],
                cwd=cwd,
                env=child_env(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            return p.returncode, p.stdout, p.stderr

    try:
        code, out, _err = run(["--version"], 15)
        if code == 0 and out.strip():
            info["version"] = out.strip().splitlines()[0]
    except Exception as exc:  # noqa: BLE001
        info["message"] = f"Could not run Claude Code: {exc}"
        return info

    try:
        code, out, _err = run(["auth", "status", "--json"], 20)
        data = json.loads(out) if out.strip().startswith("{") else None
        if isinstance(data, dict):
            # copy only non-identifying fields; never emails, org names or ids
            if isinstance(data.get("loggedIn"), bool):
                info["logged_in"] = data["loggedIn"]
            for src, dst in (("authMethod", "auth_method"), ("apiProvider", "api_provider")):
                if isinstance(data.get(src), str):
                    info[dst] = data[src]
        elif code != 0:
            info["logged_in"] = False
    except Exception:  # noqa: BLE001 - older CLIs may lack `auth status`
        pass

    if info["logged_in"] is False:
        info["message"] = f"Claude Code is not signed in. {_LOGIN_HINT}"
    else:
        info["available"] = True
        if api_key_billing:
            info["message"] = (
                "Using ANTHROPIC_API_KEY (KITCUT_CLAUDE_USE_API_KEY=1): calls are "
                "billed to the API, not your Claude plan."
            )
    return info
