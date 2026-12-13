"""FastAPI application entrypoint."""

from __future__ import annotations

import logging

from fastapi import FastAPI

from app.api.routes import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def create_app() -> FastAPI:
    """Application factory for clean testing and production deployment."""
    application = FastAPI(
        title="Fintual Portfolio Optimizer API",
        description=(
            "REST service for estimating optimal portfolios from daily returns "
            "using Mean-Variance (Markowitz) optimization with Ledoit-Wolf "
            "covariance shrinkage."
        ),
        version="1.0.0",
    )

    @application.get("/", tags=["Info"])
    async def root() -> dict[str, str]:
        return {
            "service": "Fintual Portfolio Optimizer API",
            "docs": "/docs",
            "health": "/health",
            "endpoint": "POST /optimize-portfolio",
        }

    application.include_router(router)
    return application


app = create_app()
