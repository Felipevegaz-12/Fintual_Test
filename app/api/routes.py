"""HTTP routes for the portfolio optimization REST API."""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.core.exceptions import (
    InfeasiblePortfolioError,
    InvalidCSVError,
    InvalidParameterError,
    OptimizationNumericalError,
)
from app.schemas.portfolio import HealthResponse, OptimalPortfolioResponse
from app.services.data_loader import load_returns_csv
from app.services.optimizer import optimize_portfolio

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB safeguard for Render free tier
HTTP_422_STATUS = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Liveness and readiness check endpoint."""
    return HealthResponse(status="ok")


@router.post(
    "/optimize-portfolio",
    response_model=OptimalPortfolioResponse,
    status_code=status.HTTP_200_OK,
    tags=["Portfolio Optimization"],
    summary="Estimate optimal portfolio weights from daily returns CSV",
)
async def optimize_portfolio_endpoint(
    file: UploadFile = File(
        ...,
        description="CSV file with daily returns (headers = asset tickers).",
    ),
    risk_level: float = Form(
        ...,
        description="Maximum allowed annualized volatility in decimal scale (e.g. 0.15 = 15%).",
    ),
    max_weight: float = Form(
        ...,
        description="Maximum allowed weight per asset in (0, 1] (e.g. 0.15 = 15%).",
    ),
) -> OptimalPortfolioResponse:
    """Compute an optimal Mean-Variance portfolio with Ledoit-Wolf covariance."""
    content = await file.read()
    await file.close()

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "file_too_large",
                "message": (
                    f"El archivo excede el tamaño máximo permitido "
                    f"({MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."
                ),
            },
        )

    try:
        loaded = load_returns_csv(content)
        result = optimize_portfolio(
            tickers=loaded.tickers,
            returns=loaded.returns,
            risk_level=risk_level,
            max_weight=max_weight,
        )
    except InvalidCSVError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "invalid_csv",
                "message": exc.message,
                **({"details": exc.details} if exc.details else {}),
            },
        ) from exc
    except InfeasiblePortfolioError as exc:
        raise HTTPException(
            status_code=HTTP_422_STATUS,
            detail={
                "error": "infeasible_portfolio",
                "message": exc.message,
                "requested_risk_level": exc.requested_risk_level,
                "min_achievable_risk": round(exc.min_achievable_risk, 8),
                "max_weight": exc.max_weight,
            },
        ) from exc
    except InvalidParameterError as exc:
        raise HTTPException(
            status_code=HTTP_422_STATUS,
            detail={
                "error": "invalid_parameters",
                "message": exc.message,
                **({"details": exc.details} if exc.details else {}),
            },
        ) from exc
    except OptimizationNumericalError as exc:
        logger.exception("Numerical optimization failure: %s", exc.message)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "optimization_numerical_error",
                "message": exc.message,
                **({"details": exc.details} if exc.details else {}),
            },
        ) from exc

    return OptimalPortfolioResponse(optimal_portfolio=result.weights)
