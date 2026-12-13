"""Domain exceptions for the portfolio optimization service.

Keeping domain errors decoupled from HTTP frameworks makes the core logic
independently testable and lets the API layer map each failure class to the
appropriate HTTP status code:
- InvalidCSVError -> 400 Bad Request
- InvalidParameterError / InfeasiblePortfolioError -> 422 Unprocessable Entity
- OptimizationNumericalError -> 500 Internal Server Error
"""

from __future__ import annotations

from typing import Any


class PortfolioOptimizerError(Exception):
    """Base exception for all domain-level errors."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InvalidCSVError(PortfolioOptimizerError):
    """Raised when the uploaded CSV cannot be parsed or fails data validation."""


class InvalidParameterError(PortfolioOptimizerError):
    """Raised when optimization parameters violate domain bounds."""


class InfeasiblePortfolioError(PortfolioOptimizerError):
    """Raised when no mathematically feasible portfolio satisfies the constraints."""

    def __init__(
        self,
        message: str,
        *,
        requested_risk_level: float,
        min_achievable_risk: float,
        max_weight: float,
    ) -> None:
        details = {
            "requested_risk_level": round(float(requested_risk_level), 8),
            "min_achievable_risk": round(float(min_achievable_risk), 8),
            "max_weight": float(max_weight),
        }
        super().__init__(message, details=details)
        self.requested_risk_level = float(requested_risk_level)
        self.min_achievable_risk = float(min_achievable_risk)
        self.max_weight = float(max_weight)


class OptimizationNumericalError(PortfolioOptimizerError):
    """Raised when the numerical solver fails to converge or violates tolerances."""
