"""Serve the built frontend (`frontend/dist`) from the API server, so one
process on one port is the whole app (`make run`).

`make dev` still runs Vite on its own port with hot reload; this module only
matters when `frontend/dist` exists.

The files are served from the router's fallback (`Router.default`), which
Starlette calls only when no route matched. Routes registered later (another
module's endpoints, a router included after this) therefore always win, and
`/api/...` and `/ws/...` never reach this code except to get their usual 404.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from starlette.responses import FileResponse, PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from . import storage

DIST_DIR = storage.BASE_DIR / "frontend" / "dist"

# Vite puts content-hashed bundles under assets/: a changed file gets a new
# name, so these can be cached for good. Everything else (index.html above
# all) must be revalidated, or a rebuilt UI would load yesterday's bundle.
IMMUTABLE = "public, max-age=31536000, immutable"
REVALIDATE = "no-cache"

NOT_BUILT = (
    "kitcut is running, but its web interface has not been built yet.\n"
    "Start it with `make run` (which builds it), or build it once with\n"
    "`cd frontend && npm install && npm run build`, then reload this page.\n"
    "For development, `make dev` serves the interface at http://localhost:5173.\n"
)

_RESERVED = ("/api", "/ws")


def _reserved(path: str) -> bool:
    return any(path == p or path.startswith(p + "/") for p in _RESERVED)


def _file_in(dist: Path, rel: str) -> Path | None:
    """`rel` inside `dist` as an existing regular file, never outside it."""
    if not rel:
        return None
    try:
        root = dist.resolve()
        target = (root / rel).resolve()
    except (OSError, RuntimeError, ValueError):  # ValueError: a NUL byte in the path
        return None
    if root not in target.parents or not target.is_file():
        return None
    return target


def _response(scope: Scope, dist: Path):
    path: str = scope.get("path", "/")
    rel = path.lstrip("/")
    index = dist / "index.html"
    if not index.is_file():
        return PlainTextResponse(NOT_BUILT, status_code=503)
    found = _file_in(dist, rel)
    if found is not None:
        hashed = rel.startswith("assets/")
        return FileResponse(found, headers={"Cache-Control": IMMUTABLE if hashed else REVALIDATE})
    if rel.startswith("assets/"):
        # a missing bundle must not turn into an HTML page the browser then
        # tries to run as JavaScript
        return PlainTextResponse("Not Found", status_code=404)
    # client-side routes (any other path) get the app itself
    return FileResponse(index, headers={"Cache-Control": REVALIDATE})


def install(app: FastAPI, dist: Path | None = None) -> None:
    """Make `app` serve the built UI for every GET/HEAD request no route
    handles. `dist` defaults to `DIST_DIR`, looked up per request, so building
    the UI while the server runs needs no restart."""
    fallback: ASGIApp = app.router.default

    async def serve(scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") not in ("GET", "HEAD")
            or _reserved(scope.get("path", ""))
        ):
            await fallback(scope, receive, send)
            return
        response = _response(scope, dist if dist is not None else DIST_DIR)
        await response(scope, receive, send)

    app.router.default = serve
