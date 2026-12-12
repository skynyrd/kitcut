"""A stand-in for the `claude` CLI, used by the tests (never by the app).

`install(dir)` writes it as an executable script selected through
KITCUT_CLAUDE_BIN. Behaviour is chosen with environment variables, which the
app passes through to the child:

    KITCUT_STUB_MODE     ok | no_structured | is_error0 | api_error0 | exit1 |
                         garbage | hang | slow | model_reject
    KITCUT_STUB_RECORD   file to append one JSON line per call (argv, stdin,
                         cwd, ANTHROPIC_* variable names, pid)
    KITCUT_STUB_EVENTS   file to append "start"/"end" timestamps (slow mode)
    KITCUT_STUB_OUTPUT   JSON to return as structured_output
    KITCUT_STUB_REMOVE   comma-separated words: return a removal for every
                         numbered word "[N]word" on stdin with that text
    KITCUT_STUB_AUTH     JSON printed by `auth status`
    KITCUT_STUB_UNKNOWN_FLAGS  comma-separated flags this "version" does not
                         know: refused like the real option parser does
                         ("error: unknown option '--x'", exit 1, no stdout)
    KITCUT_STUB_BAD_VALUE_FLAGS  flags whose given value is refused
                         ("error: option '--x <v>' argument 'y' is invalid")
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

SCRIPT = r'''
import json, os, re, sys, time

args = sys.argv[1:]
mode = os.environ.get("KITCUT_STUB_MODE", "ok")

if args[:1] == ["--version"]:
    print("9.9.9 (Claude Code)")
    sys.exit(0)
if args[:2] == ["auth", "status"]:
    print(os.environ.get("KITCUT_STUB_AUTH") or json.dumps({
        "loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty",
        "email": "someone@example.com", "orgName": "Secret Org", "orgId": "org-123",
    }))
    sys.exit(0)

stdin = sys.stdin.read()
rec = os.environ.get("KITCUT_STUB_RECORD")
if rec:
    with open(rec, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "args": args, "stdin": stdin, "cwd": os.getcwd(),
            "cwd_files": os.listdir("."), "pid": os.getpid(),
            "anthropic_env": sorted(k for k in os.environ if k.startswith("ANTHROPIC_")),
        }) + "\n")


# like the real option parser: refuse before any request, first offender wins
unknown = {f for f in os.environ.get("KITCUT_STUB_UNKNOWN_FLAGS", "").split(",") if f}
bad_value = {f for f in os.environ.get("KITCUT_STUB_BAD_VALUE_FLAGS", "").split(",") if f}
for k, a in enumerate(args):
    if a in unknown:
        sys.stderr.write(f"error: unknown option '{a}'\n")
        sys.exit(1)
    if a in bad_value:
        value = args[k + 1] if k + 1 < len(args) else ""
        sys.stderr.write(f"error: option '{a} <value>' argument '{value}' is invalid. "
                         "Allowed choices are a, b.\n")
        sys.exit(1)


def envelope(**kw):
    base = {"type": "result", "subtype": "success", "is_error": False, "result": "",
            "session_id": "stub-session", "num_turns": 2, "total_cost_usd": 0.01,
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "modelUsage": {"stub-model": {"inputTokens": 10}}}
    base.update(kw)
    return json.dumps(base)


def answer():
    out = os.environ.get("KITCUT_STUB_OUTPUT")
    if out:
        return json.loads(out)
    targets = {t for t in os.environ.get("KITCUT_STUB_REMOVE", "").split(",") if t}
    removals = []
    for m in re.finditer(r"\[(\d+)\](\S+)", stdin):
        if m.group(2).strip(".,!?:") in targets:
            i = int(m.group(1))
            removals.append({"start": i, "end": i, "kind": "retake",
                             "confidence": 0.9, "note": "stub"})
    return {"removals": removals}


if mode == "ok":
    print(envelope(structured_output=answer()))
elif mode == "no_structured":
    print(envelope(result="I could not produce the requested format."))
elif mode == "is_error0":
    print(envelope(is_error=True, result="Not logged in · Please run /login"))
elif mode == "api_error0":
    print(envelope(is_error=True, result="API Error: 500 internal server error"))
elif mode == "exit1":
    sys.stderr.write("something broke badly\n")
    sys.exit(1)
elif mode == "garbage":
    print("hello, this is not json")
elif mode == "hang":
    time.sleep(60)
elif mode == "slow":
    ev = os.environ["KITCUT_STUB_EVENTS"]
    with open(ev, "a") as f:
        f.write(f"start {time.time()}\n")
    time.sleep(float(os.environ.get("KITCUT_STUB_SLEEP", "0.4")))
    with open(ev, "a") as f:
        f.write(f"end {time.time()}\n")
    print(envelope(structured_output=answer()))
elif mode == "model_reject":
    if "--model" in args:
        print(envelope(is_error=True, num_turns=1, total_cost_usd=0, api_error_status=404,
                       result="There's an issue with the selected model (x). "
                              "It may not exist or you may not have access to it."))
        sys.exit(1)
    print(envelope(structured_output=answer()))
'''


def install(directory: Path) -> Path:
    path = Path(directory) / "claude"
    path.write_text(f"#!{sys.executable}\n{SCRIPT}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def clean_env(monkeypatch) -> None:
    """Remove every kitcut/stub variable so each test starts from defaults."""
    for k in list(os.environ):
        if k.startswith("KITCUT_"):
            monkeypatch.delenv(k, raising=False)
