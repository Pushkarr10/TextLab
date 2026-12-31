"""Starlette ASGI entry point for TextLab's low-latency local REST + WebSocket API."""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware

from backend.app.api.routes import build_routes
from backend.app.core.config import Settings
from backend.app.services.runtime import TextLabRuntime


def create_app(settings: Settings | None = None) -> Starlette:
    runtime = TextLabRuntime(settings=settings)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        app.state.runtime = runtime
        try:
            yield
        finally:
            runtime.shutdown()

    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=[
                "http://127.0.0.1:8501",
                "http://localhost:8501",
                "http://127.0.0.1:5173",
                "http://localhost:5173",
            ],
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type"],
        )
    ]

    app = Starlette(routes=build_routes(), middleware=middleware, lifespan=lifespan)
    app.state.runtime = runtime
    return app


app = create_app()
