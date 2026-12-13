"""Pydantic response schemas for the portfolio optimization API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class OptimalPortfolioResponse(BaseModel):
    """Exact JSON contract required by the API specification."""

    optimal_portfolio: dict[str, float] = Field(
        ...,
        description="Mapping of asset ticker to optimal portfolio weight.",
        examples=[
            {
                "SPY US Equity": 0.1,
                "FTEC US Equity": 0.15,
                "QQQM US Equity": 0.15,
            }
        ],
    )


class HealthResponse(BaseModel):
    """Health check response for deployment readiness probes (e.g. Render)."""

    status: str = Field(default="ok")
