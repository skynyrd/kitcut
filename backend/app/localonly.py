"""Only pages served by kitcut itself may talk to it.

kitcut listens on this machine only, but a browser on this machine also runs
other sites' scripts, and those can send requests to it. Two kinds are refused:

* A request whose Host header is not one of this machine's own names. A site
  can point a host name of its own at 127.0.0.1 and then read kitcut's answers
  as if they were its own pages: folder listings, transcripts, the videos.
* A request that changes something (anything but GET, HEAD and OPTIONS), or
  opens a socket, and says in its Origin header that another site sent it.

KITCUT_ALLOWED_HOSTS adds host names (comma-separated), for example to use
kitcut from another device at home; `*` turns the check off.
"""

from __future__ import annotations

import os

from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})  # testserver: the test client
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
REFUSED = (
    "kitcut only answers pages it serves itself, on this computer "
    "(set KITCUT_ALLOWED_HOSTS to open it to other host names)."
)


def allowed_hosts() -> frozenset[str] | None:
    """Host names that may reach the app; None when any may."""
    extra = {h.strip().lower() for h in os.environ.get("KITCUT_ALLOWED_HOSTS", "").split(",") if h.strip()}
    if "*" in extra:
        return None
    return LOCAL_HOSTS | extra


def hostname(value: str) -> str:
    """The host name in a Host header or an Origin, lower case, without scheme,
    port or path (`[::1]:8000` → `::1`)."""
    v = value.strip().lower()
    if "://" in v:
        v = v.split("://", 1)[1]
    v = v.split("/", 1)[0]
    if v.startswith("["):
        return v[1:].split("]", 1)[0]
    return v.rsplit(":", 1)[0] if v.count(":") == 1 else v


class LocalOnly:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket") and not self._allowed(scope):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await PlainTextResponse(REFUSED, status_code=403)(scope, receive, send)
            return
        await self.app(scope, receive, send)

    @staticmethod
    def _allowed(scope: Scope) -> bool:
        hosts = allowed_hosts()
        if hosts is None:
            return True
        headers = dict(scope.get("headers") or [])
        if hostname(headers.get(b"host", b"").decode("latin-1")) not in hosts:
            return False
        origin = headers.get(b"origin")
        if origin is None:
            return True  # not a browser's cross-site request (those always carry it)
        if scope["type"] == "http" and scope.get("method") in SAFE_METHODS:
            return True  # reading: the browser keeps the answer from other sites
        return hostname(origin.decode("latin-1")) in hosts
