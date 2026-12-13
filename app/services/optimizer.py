"""Mean-Variance (Markowitz) portfolio optimizer with Ledoit-Wolf shrinkage.

Mathematical formulation:
    Given daily return observations R of shape (T, N):
      - Annualized expected returns:   mu = mean(R, axis=0) * 252
      - Regularized daily covariance:  Sigma_lw = LedoitWolf(R)
      - Annualized covariance:         Sigma = Sigma_lw * 252

    Optimization problem (long-only, fully invested, capped weights):
        maximize    w^T mu
        subject to  w^T Sigma w <= risk_level^2
                    sum(w) = 1
                    0 <= w_i <= max_weight  for all i = 1..N

Resolution strategy:
    1. Validate input parameters (risk_level > 0, 0 < max_weight <= 1,
       N * max_weight >= 1).
    2. Stage 1 (GMV): Solve the Global Minimum Variance portfolio subject to
       0 <= w_i <= max_weight and sum(w) = 1. Verify solver convergence.
       If sigma_GMV > risk_level, raise InfeasiblePortfolioError (HTTP 422)
       reporting the exact minimum achievable risk.
    3. Stage 2 (Max Return): Starting from the feasible GMV warm start,
       maximize expected return subject to the normalized variance constraint
       1 - (w^T Sigma w) / risk_level^2 >= 0.
    4. Mathematical verification: Verify solver convergence, sum(w) == 1,
       weight bounds, and volatility <= risk_level. Distinguish numerical
       failures (OptimizationNumericalError -> HTTP 500) from true
       infeasibility (InfeasiblePortfolioError -> HTTP 422).
    5. Constraint-preserving rounding to at least 8 decimal places.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from app.core.exceptions import (
    InfeasiblePortfolioError,
    InvalidParameterError,
    OptimizationNumericalError,
)

TRADING_DAYS_PER_YEAR = 252
DEFAULT_WEIGHT_DECIMALS = 8

# Numerical tolerances for strict post-optimization verification.
SUM_TOL = 1e-6
BOUND_TOL = 1e-6
RISK_TOL = 1e-6
FEASIBILITY_RISK_TOL = 1e-7
SOLVER_FTOL = 1e-12
SOLVER_MAXITER = 1000


@dataclass(frozen=True)
class LedoitWolfResult:
    """Result of the analytical Ledoit-Wolf covariance estimator."""

    covariance: np.ndarray  # Shape (N, N), daily regularized covariance
    shrinkage: float  # Optimal shrinkage intensity in [0, 1]


@dataclass(frozen=True)
class OptimizationOutput:
    """Validated optimization output and diagnostic metrics."""

    weights: dict[str, float]
    expected_annual_return: float
    annual_volatility: float
    min_achievable_volatility: float
    shrinkage: float


def ledoit_wolf_covariance(returns: np.ndarray) -> LedoitWolfResult:
    """Estimate daily covariance using Ledoit-Wolf (2004) shrinkage to scaled identity.

    Implements the analytical optimal shrinkage estimator of Ledoit & Wolf (2004),
    shrinking the MLE sample covariance matrix S toward mu * I where
    mu = trace(S) / N:

        Sigma_LW = (1 - alpha) * S + alpha * mu * I

    Args:
        returns: 2D array of shape (T, N) with finite daily returns (T >= 2, N >= 1).

    Returns:
        LedoitWolfResult containing the symmetric regularized covariance matrix
        and optimal shrinkage intensity alpha in [0, 1].
    """
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise InvalidParameterError(
            "La matriz de retornos debe ser 2D con al menos 2 filas y 1 activo."
        )
    if not np.isfinite(arr).all():
        raise InvalidParameterError(
            "La matriz de retornos contiene valores no finitos."
        )

    n_samples, n_features = arr.shape
    centered = arr - np.mean(arr, axis=0, keepdims=True)

    # MLE empirical covariance S = (1/T) X^T X
    emp_cov = (centered.T @ centered) / n_samples
    mu = float(np.trace(emp_cov)) / n_features

    # Special case: 1D or zero-variance everywhere
    if n_features == 1:
        return LedoitWolfResult(
            covariance=emp_cov.copy(),
            shrinkage=0.0,
        )

    # delta^2 = ||S - mu * I||_F^2 / N  (scaled identically to numerator beta^2)
    target = mu * np.eye(n_features, dtype=np.float64)
    diff = emp_cov - target
    delta2 = float(np.sum(diff * diff)) / n_features

    if delta2 <= 0.0:
        # Empirical covariance is already an exact multiple of the identity matrix.
        return LedoitWolfResult(
            covariance=0.5 * (emp_cov + emp_cov.T),
            shrinkage=0.0,
        )

    # beta^2 = (1 / (T * N)) * sum_{i,j} [ (1/T) sum_t x_{ti}^2 x_{tj}^2 - S_{ij}^2 ]
    centered_sq = centered * centered
    fourth_moment = (centered_sq.T @ centered_sq) / n_samples
    beta2_unclamped = float(np.sum(fourth_moment - emp_cov * emp_cov)) / (
        n_samples * n_features
    )
    beta2 = min(max(beta2_unclamped, 0.0), delta2)
    shrinkage = beta2 / delta2

    shrunk_cov = (1.0 - shrinkage) * emp_cov + shrinkage * target
    # Enforce exact symmetry against floating-point rounding drift.
    shrunk_cov = 0.5 * (shrunk_cov + shrunk_cov.T)

    return LedoitWolfResult(covariance=shrunk_cov, shrinkage=float(shrinkage))


def _portfolio_variance(weights: np.ndarray, cov: np.ndarray) -> float:
    var = float(weights @ cov @ weights)
    return max(var, 0.0)


def _portfolio_volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    return math.sqrt(_portfolio_variance(weights, cov))


def _validate_parameters(
    tickers: list[str],
    returns: np.ndarray,
    risk_level: float,
    max_weight: float,
) -> None:
    if not tickers:
        raise InvalidParameterError("Debe existir al menos un ticker.")
    if returns.ndim != 2 or returns.shape[1] != len(tickers):
        raise InvalidParameterError(
            "La cantidad de tickers no coincide con las columnas de retornos."
        )
    if returns.shape[0] < 2:
        raise InvalidParameterError(
            "Se requieren al menos 2 observaciones de retornos."
        )

    if not math.isfinite(risk_level) or risk_level <= 0.0:
        raise InvalidParameterError(
            "El parámetro 'risk_level' debe ser un número finito estrictamente mayor que 0.",
            details={"risk_level": risk_level},
        )

    if not math.isfinite(max_weight) or max_weight <= 0.0 or max_weight > 1.0:
        raise InvalidParameterError(
            "El parámetro 'max_weight' debe estar en el rango (0, 1].",
            details={"max_weight": max_weight},
        )

    n_assets = len(tickers)
    if n_assets * max_weight < 1.0 - 1e-12:
        min_required = 1.0 / n_assets
        raise InvalidParameterError(
            f"Con {n_assets} activos y max_weight={max_weight}, la suma máxima "
            f"posible de pesos es {n_assets * max_weight:.6f} < 1.0. "
            f"Se requiere max_weight >= {min_required:.8f}.",
            details={
                "n_assets": n_assets,
                "max_weight": max_weight,
                "min_required_max_weight": round(min_required, 8),
            },
        )


def _solve_slsqp(
    fun,
    jac,
    x0: np.ndarray,
    bounds: list[tuple[float, float]],
    constraints: list[dict],
) -> OptimizeResult:
    """Wrapper around scipy.optimize.minimize(SLSQP) for testability and clarity."""
    return minimize(
        fun=fun,
        x0=x0,
        method="SLSQP",
        jac=jac,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": SOLVER_FTOL, "maxiter": SOLVER_MAXITER},
    )


def _verify_solution(
    weights: np.ndarray,
    cov_ann: np.ndarray,
    max_weight: float,
    risk_level: float | None,
    stage_name: str,
) -> float:
    """Strictly verify mathematical feasibility of a candidate weight vector."""
    if not np.isfinite(weights).all():
        raise OptimizationNumericalError(
            f"El optimizador produjo pesos no finitos en la etapa '{stage_name}'."
        )

    weight_sum = float(np.sum(weights))
    if abs(weight_sum - 1.0) > SUM_TOL:
        raise OptimizationNumericalError(
            f"Los pesos no suman 1 en la etapa '{stage_name}' (suma={weight_sum:.10f})."
        )

    min_w = float(np.min(weights))
    max_w = float(np.max(weights))
    if min_w < -BOUND_TOL or max_w > max_weight + BOUND_TOL:
        raise OptimizationNumericalError(
            f"Los pesos violan los límites [0, {max_weight}] en la etapa '{stage_name}' "
            f"(min={min_w:.10f}, max={max_w:.10f})."
        )

    vol = _portfolio_volatility(weights, cov_ann)
    if not math.isfinite(vol):
        raise OptimizationNumericalError(
            f"La volatilidad calculada no es finita en la etapa '{stage_name}'."
        )

    if risk_level is not None and vol > risk_level + RISK_TOL:
        raise OptimizationNumericalError(
            f"La solución de la etapa '{stage_name}' excede el límite de riesgo "
            f"(vol={vol:.10f} > risk_level={risk_level:.10f})."
        )

    return vol


def _round_to_decimals_preserving_sum_and_bounds(
    weights: np.ndarray,
    max_weight: float,
    decimals: int,
) -> np.ndarray | None:
    """Round weights to `decimals` decimal places using capped largest-remainder.

    Returns None if `max_weight` itself cannot accommodate a sum of 1.0 at the
    requested decimal precision (e.g. N=3 and max_weight=1/3 at 8 decimals).
    """
    scale = 10**decimals
    cleaned = np.clip(weights, 0.0, max_weight)
    total = float(np.sum(cleaned))
    if total <= 0.0:
        return None
    cleaned = cleaned / total

    # Maximum integer ticks allowed per asset so that ticks / scale <= max_weight.
    max_ticks = int(math.floor(max_weight * scale + 1e-12))
    if max_ticks * len(cleaned) < scale:
        return None

    scaled = cleaned * scale
    base_ticks = np.minimum(np.floor(scaled).astype(np.int64), max_ticks)
    remainder = scaled - base_ticks
    deficit = int(scale - int(np.sum(base_ticks)))

    if deficit < 0:
        # Remove excess ticks from smallest remainders among positive entries.
        order = np.argsort(remainder)
        for idx in order:
            if deficit == 0:
                break
            removable = min(int(base_ticks[idx]), -deficit)
            if removable > 0:
                base_ticks[idx] -= removable
                deficit += removable
    elif deficit > 0:
        # Distribute remaining ticks to largest fractional remainders respecting max_ticks.
        order = np.argsort(-remainder)
        for idx in order:
            if deficit == 0:
                break
            room = max_ticks - int(base_ticks[idx])
            if room > 0:
                add = min(room, deficit)
                base_ticks[idx] += add
                deficit -= add

    if deficit != 0:
        return None

    return np.round(base_ticks / scale, decimals)


def _finalize_weights(
    raw_weights: np.ndarray,
    gmv_weights: np.ndarray,
    cov_ann: np.ndarray,
    max_weight: float,
    risk_level: float,
    min_decimals: int = DEFAULT_WEIGHT_DECIMALS,
) -> tuple[np.ndarray, float]:
    """Round weights to at least `min_decimals` while guaranteeing ALL constraints.

    Tries 8, 10, and 12 decimal places. If rounding right on an active risk
    boundary nudges volatility microscopically above `risk_level`, blends a tiny
    convex combination with the feasible GMV portfolio before retrying.
    """
    # Zero out sub-noise weights first for cleaner allocations.
    candidate = np.where(np.abs(raw_weights) < 1e-12, 0.0, raw_weights)

    for decimals in (min_decimals, 10, 12):
        rounded = _round_to_decimals_preserving_sum_and_bounds(
            candidate, max_weight=max_weight, decimals=decimals
        )
        if rounded is not None:
            vol = _portfolio_volatility(rounded, cov_ann)
            if (
                abs(float(np.sum(rounded)) - 1.0) <= 1e-8
                and float(np.min(rounded)) >= 0.0
                and float(np.max(rounded)) <= max_weight + 1e-12
                and vol <= risk_level + 1e-9
            ):
                return rounded, vol

        # If right on the active risk boundary, nudge slightly toward GMV and retry.
        for alpha in (1e-6, 1e-5, 1e-4):
            blended = (1.0 - alpha) * candidate + alpha * gmv_weights
            rounded = _round_to_decimals_preserving_sum_and_bounds(
                blended, max_weight=max_weight, decimals=decimals
            )
            if rounded is not None:
                vol = _portfolio_volatility(rounded, cov_ann)
                if (
                    abs(float(np.sum(rounded)) - 1.0) <= 1e-8
                    and float(np.min(rounded)) >= 0.0
                    and float(np.max(rounded)) <= max_weight + 1e-12
                    and vol <= risk_level + 1e-9
                ):
                    return rounded, vol

    raise OptimizationNumericalError(
        "No fue posible redondear los pesos preservando simultáneamente la suma "
        "unitaria, los límites de peso y el techo de volatilidad."
    )


def optimize_portfolio(
    tickers: list[str],
    returns: np.ndarray,
    risk_level: float,
    max_weight: float,
    trading_days: int = TRADING_DAYS_PER_YEAR,
    weight_decimals: int = DEFAULT_WEIGHT_DECIMALS,
) -> OptimizationOutput:
    """Compute the optimal Mean-Variance portfolio with Ledoit-Wolf covariance.

    Args:
        tickers: Ordered list of N asset tickers.
        returns: Daily return matrix of shape (T, N), raw as provided in CSV.
        risk_level: Maximum allowed annualized volatility (decimal, e.g. 0.15 = 15%).
        max_weight: Maximum allowed weight per asset in (0, 1].
        trading_days: Annualization factor (default 252 US trading days/year).
        weight_decimals: Minimum decimal places for returned portfolio weights (>= 8).

    Returns:
        OptimizationOutput with validated rounded weights and portfolio metrics.

    Raises:
        InvalidParameterError: Invalid parameters or impossible weight cap (N*max_weight < 1).
        InfeasiblePortfolioError: Minimum achievable volatility exceeds risk_level.
        OptimizationNumericalError: Solver failed to converge or failed verification.
    """
    _validate_parameters(tickers, returns, risk_level, max_weight)

    n_assets = len(tickers)
    mu_ann = np.mean(returns, axis=0) * trading_days
    lw = ledoit_wolf_covariance(returns)
    cov_ann = lw.covariance * trading_days

    # Degenerate single-asset universe: unique fully-invested weight is [1.0].
    if n_assets == 1:
        single_w = np.array([1.0], dtype=np.float64)
        single_vol = _portfolio_volatility(single_w, cov_ann)
        if single_vol > risk_level + FEASIBILITY_RISK_TOL:
            raise InfeasiblePortfolioError(
                f"No existe un portafolio factible con volatilidad anualizada <= "
                f"{risk_level:.6f}. Con el único activo disponible, la volatilidad "
                f"mínima alcanzable es {single_vol:.6f}.",
                requested_risk_level=risk_level,
                min_achievable_risk=single_vol,
                max_weight=max_weight,
            )
        return OptimizationOutput(
            weights={tickers[0]: 1.0},
            expected_annual_return=float(mu_ann[0]),
            annual_volatility=single_vol,
            min_achievable_volatility=single_vol,
            shrinkage=lw.shrinkage,
        )

    bounds = [(0.0, float(max_weight))] * n_assets
    ones = np.ones(n_assets, dtype=np.float64)
    sum_constraint = {
        "type": "eq",
        "fun": lambda w: float(np.sum(w) - 1.0),
        "jac": lambda w: ones,
    }
    w0 = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)

    # ------------------------------------------------------------------
    # Stage 1: Global Minimum Variance (GMV) portfolio under weight caps
    # ------------------------------------------------------------------
    # Scale variance objective to keep gradient magnitude well-conditioned.
    cov_scale = float(np.trace(cov_ann)) / n_assets
    if cov_scale <= 0.0:
        # All assets have zero variance -> any feasible portfolio has vol = 0.
        gmv_weights = w0.copy()
        min_vol = 0.0
    else:
        gmv_res = _solve_slsqp(
            fun=lambda w: float(w @ cov_ann @ w) / cov_scale,
            jac=lambda w: (2.0 * (cov_ann @ w)) / cov_scale,
            x0=w0,
            bounds=bounds,
            constraints=[sum_constraint],
        )
        if not gmv_res.success:
            raise OptimizationNumericalError(
                f"El optimizador numérico no convergió al calcular el portafolio "
                f"de mínima varianza: {gmv_res.message}",
                details={"stage": "gmv", "status": int(gmv_res.status)},
            )
        gmv_weights = np.asarray(gmv_res.x, dtype=np.float64)
        min_vol = _verify_solution(
            gmv_weights,
            cov_ann,
            max_weight=max_weight,
            risk_level=None,
            stage_name="gmv",
        )

    # True mathematical infeasibility check (HTTP 422, no fallback).
    if min_vol > risk_level + FEASIBILITY_RISK_TOL:
        raise InfeasiblePortfolioError(
            f"No existe un portafolio factible que cumpla risk_level={risk_level:.6f} "
            f"con max_weight={max_weight:.6f}. La volatilidad anualizada mínima "
            f"alcanzable bajo estas restricciones es {min_vol:.6f}.",
            requested_risk_level=risk_level,
            min_achievable_risk=min_vol,
            max_weight=max_weight,
        )

    # ------------------------------------------------------------------
    # Stage 2: Maximize expected return subject to volatility <= risk_level
    # ------------------------------------------------------------------
    if abs(min_vol - risk_level) <= FEASIBILITY_RISK_TOL:
        # Boundary case: requested risk equals minimum achievable risk.
        opt_weights = gmv_weights.copy()
    else:
        risk_sq = risk_level * risk_level
        risk_constraint = {
            "type": "ineq",
            "fun": lambda w: 1.0 - float(w @ cov_ann @ w) / risk_sq,
            "jac": lambda w: -(2.0 * (cov_ann @ w)) / risk_sq,
        }

        opt_res = _solve_slsqp(
            fun=lambda w: -float(w @ mu_ann),
            jac=lambda w: -mu_ann,
            x0=gmv_weights,
            bounds=bounds,
            constraints=[sum_constraint, risk_constraint],
        )
        if not opt_res.success:
            raise OptimizationNumericalError(
                f"El optimizador numérico no convergió al maximizar el retorno "
                f"esperado: {opt_res.message}",
                details={"stage": "max_return", "status": int(opt_res.status)},
            )
        opt_weights = np.asarray(opt_res.x, dtype=np.float64)

    # Strict mathematical verification BEFORE rounding.
    _verify_solution(
        opt_weights,
        cov_ann,
        max_weight=max_weight,
        risk_level=risk_level,
        stage_name="max_return",
    )

    # Round weights to >= 8 decimals while guaranteeing all constraints hold.
    final_weights, final_vol = _finalize_weights(
        raw_weights=opt_weights,
        gmv_weights=gmv_weights,
        cov_ann=cov_ann,
        max_weight=max_weight,
        risk_level=risk_level,
        min_decimals=max(weight_decimals, DEFAULT_WEIGHT_DECIMALS),
    )

    expected_return = float(final_weights @ mu_ann)
    portfolio_dict = {
        ticker: float(weight) for ticker, weight in zip(tickers, final_weights)
    }

    return OptimizationOutput(
        weights=portfolio_dict,
        expected_annual_return=expected_return,
        annual_volatility=final_vol,
        min_achievable_volatility=min_vol,
        shrinkage=lw.shrinkage,
    )
