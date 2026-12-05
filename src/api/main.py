"""FastAPI application. Run: uvicorn src.api.main:app"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..config.settings import setup_logging
from .routes import data, valuation
from .services import Services

log = logging.getLogger("bondiq.api")


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging()
        app.state.services = services or Services()
        yield

    app = FastAPI(title="BondIQ API", version="1.0.0", lifespan=lifespan,
                  description="Model estimates for illiquid bonds with conformal prediction intervals. "
                              "Estimates are not traded prices. No authentication: run on trusted networks only.")

    @app.exception_handler(ValueError)
    async def value_error(_: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(RequestValidationError)
    async def request_error(_: Request, exc: RequestValidationError):
        detail = [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.middleware("http")
    async def timing(request: Request, call_next):
        t = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - t) * 1000
        response.headers["X-Process-Time-ms"] = f"{ms:.1f}"
        log.info("%s %s %s %.1fms", request.method, request.url.path, response.status_code, ms)
        return response

    @app.get("/api/v1/health")
    def health(request: Request):
        svc = request.app.state.services
        meta = svc.engine.bundle.meta
        return {"status": "ok", "model_version": meta["model_version"], "dataset": meta["dataset_label"],
                "bonds": svc.db.count_bonds()}

    app.include_router(data.router)
    app.include_router(valuation.router)
    return app


app = create_app()
