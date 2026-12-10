"""Starlette HTTP application exposing GET /health and POST /decide."""

from __future__ import annotations

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.engine import NightWatchEngine
from app.models import ValidationError

engine = NightWatchEngine()


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok"}, status_code=200)


async def decide(request: Request) -> JSONResponse:
    raw_body = await request.body()
    try:
        status, body = await engine.handle_event(raw_body)
    except ValidationError as exc:
        return JSONResponse({"error": exc.code}, status_code=exc.status)
    return JSONResponse(body, status_code=status)


routes = [
    Route("/health", health, methods=["GET"]),
    Route("/decide", decide, methods=["POST"]),
    Route("/nightwatch/health", health, methods=["GET"]),
    Route("/nightwatch/decide", decide, methods=["POST"]),
]

app = Starlette(routes=routes)
