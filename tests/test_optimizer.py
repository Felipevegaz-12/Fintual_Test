"""Unit tests for Ledoit-Wolf estimation and Mean-Variance optimization."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from sklearn.covariance import LedoitWolf

from app.core.exceptions import (
    InfeasiblePortfolioError,
    InvalidParameterError,
    OptimizationNumericalError,
)
from app.services.data_loader import load_returns_csv
from app.services.optimizer import (
    TRADING_DAYS_PER_YEAR,
    ledoit_wolf_covariance,
    optimize_portfolio,
)

DATASET_PATH = Path(__file__).resolve().parent.parent / "Dataset" / "returns.csv"


@pytest.fixture(scope="module")
def real_dataset():
    return load_returns_csv(DATASET_PATH.read_bytes())


# ---------------------------------------------------------------------------
# Cross-verification of NumPy Ledoit-Wolf against scikit-learn LedoitWolf
# ---------------------------------------------------------------------------


def test_ledoit_wolf_matches_sklearn_on_real_dataset(real_dataset) -> None:
    lw_numpy = ledoit_wolf_covariance(real_dataset.returns)
    lw_sklearn = LedoitWolf(assume_centered=False).fit(real_dataset.returns)

    shrinkage_diff = abs(lw_numpy.shrinkage - float(lw_sklearn.shrinkage_))
    cov_max_diff = float(np.max(np.abs(lw_numpy.covariance - lw_sklearn.covariance_)))

    assert shrinkage_diff < 1e-12, f"Shrinkage diff too large: {shrinkage_diff}"
    assert cov_max_diff < 1e-14, f"Covariance max diff too large: {cov_max_diff}"
    assert np.allclose(lw_numpy.covariance, lw_sklearn.covariance_, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize(
    "n_samples,n_assets,seed",
    [
        (250, 5, 42),
        (50, 20, 7),  # T > N moderately
        (10, 15, 99),  # High-dimensional: N > T
        (500, 1, 13),  # Single asset
    ],
)
def test_ledoit_wolf_matches_sklearn_on_synthetic_matrices(
    n_samples: int, n_assets: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    # Create correlated returns
    factor = rng.normal(0.0, 0.01, size=(n_samples, 1))
    noise = rng.normal(0.0, 0.015, size=(n_samples, n_assets))
    returns = factor + noise

    lw_numpy = ledoit_wolf_covariance(returns)
    lw_sklearn = LedoitWolf(assume_centered=False).fit(returns)

    assert np.isclose(lw_numpy.shrinkage, lw_sklearn.shrinkage_, rtol=1e-11, atol=1e-12)
    assert np.allclose(lw_numpy.covariance, lw_sklearn.covariance_, rtol=1e-11, atol=1e-14)
    # Must be symmetric positive semi-definite
    assert np.allclose(lw_numpy.covariance, lw_numpy.covariance.T)
    eigvals = np.linalg.eigvalsh(lw_numpy.covariance)
    assert float(np.min(eigvals)) >= -1e-15


# ---------------------------------------------------------------------------
# Optimization tests on real Dataset/returns.csv
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("risk_level", [0.10, 0.12, 0.15, 0.19, 1.0])
def test_optimize_real_dataset_feasible_frontier(real_dataset, risk_level: float) -> None:
    max_weight = 0.15
    result = optimize_portfolio(
        tickers=real_dataset.tickers,
        returns=real_dataset.returns,
        risk_level=risk_level,
        max_weight=max_weight,
    )

    weights = np.array(list(result.weights.values()), dtype=np.float64)
    assert list(result.weights.keys()) == real_dataset.tickers
    assert np.isclose(np.sum(weights), 1.0, atol=1e-8)
    assert float(np.min(weights)) >= 0.0
    assert float(np.max(weights)) <= max_weight + 1e-12
    assert result.annual_volatility <= risk_level + 1e-7

    # Independent recalculation of volatility from returned weights
    cov_ann = ledoit_wolf_covariance(real_dataset.returns).covariance * TRADING_DAYS_PER_YEAR
    recomputed_vol = float(np.sqrt(weights @ cov_ann @ weights))
    assert np.isclose(recomputed_vol, result.annual_volatility, atol=1e-9)
    assert recomputed_vol <= risk_level + 1e-7


def test_expected_return_is_monotonic_in_risk_level(real_dataset) -> None:
    max_weight = 0.15
    r_low = optimize_portfolio(real_dataset.tickers, real_dataset.returns, 0.10, max_weight)
    r_mid = optimize_portfolio(real_dataset.tickers, real_dataset.returns, 0.14, max_weight)
    r_high = optimize_portfolio(real_dataset.tickers, real_dataset.returns, 1.0, max_weight)

    assert r_low.expected_annual_return < r_mid.expected_annual_return
    assert r_mid.expected_annual_return < r_high.expected_annual_return


def test_infeasible_risk_level_raises_422_domain_error(real_dataset) -> None:
    with pytest.raises(InfeasiblePortfolioError) as exc_info:
        optimize_portfolio(
            tickers=real_dataset.tickers,
            returns=real_dataset.returns,
            risk_level=0.05,
            max_weight=0.15,
        )

    err = exc_info.value
    assert err.requested_risk_level == 0.05
    assert err.min_achievable_risk > 0.05
    assert np.isclose(err.min_achievable_risk, 0.0942, atol=0.002)


def test_boundary_risk_level_equal_to_min_achievable(real_dataset) -> None:
    baseline = optimize_portfolio(
        tickers=real_dataset.tickers,
        returns=real_dataset.returns,
        risk_level=1.0,
        max_weight=0.15,
    )
    exact_min = baseline.min_achievable_volatility

    res = optimize_portfolio(
        tickers=real_dataset.tickers,
        returns=real_dataset.returns,
        risk_level=exact_min,
        max_weight=0.15,
    )
    weights = np.array(list(res.weights.values()))
    assert np.isclose(np.sum(weights), 1.0, atol=1e-8)
    assert res.annual_volatility <= exact_min + 1e-6


# ---------------------------------------------------------------------------
# Parameter boundary & edge case tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "risk_level,max_weight",
    [
        (0.0, 0.5),
        (-0.1, 0.5),
        (float("nan"), 0.5),
        (float("inf"), 0.5),
        (0.2, 0.0),
        (0.2, -0.2),
        (0.2, 1.05),
        (0.2, 0.05),  # 12 * 0.05 = 0.60 < 1.0
    ],
)
def test_invalid_parameters_raise_invalid_parameter_error(
    real_dataset, risk_level: float, max_weight: float
) -> None:
    with pytest.raises(InvalidParameterError):
        optimize_portfolio(
            tickers=real_dataset.tickers,
            returns=real_dataset.returns,
            risk_level=risk_level,
            max_weight=max_weight,
        )


def test_exact_equal_weight_boundary_max_weight_one_over_n() -> None:
    rng = np.random.default_rng(0)
    returns = rng.normal(0.0005, 0.01, size=(100, 4))
    tickers = ["A", "B", "C", "D"]

    # max_weight = 0.25 with 4 assets forces exact equal weights [0.25, 0.25, 0.25, 0.25]
    res = optimize_portfolio(tickers, returns, risk_level=1.0, max_weight=0.25)
    for w in res.weights.values():
        assert np.isclose(w, 0.25, atol=1e-8)


def test_single_asset_feasible_and_infeasible() -> None:
    rng = np.random.default_rng(1)
    returns = rng.normal(0.0004, 0.01, size=(100, 1))
    tickers = ["ONLY"]

    res = optimize_portfolio(tickers, returns, risk_level=0.50, max_weight=1.0)
    assert res.weights == {"ONLY": 1.0}

    with pytest.raises(InfeasiblePortfolioError):
        optimize_portfolio(tickers, returns, risk_level=0.01, max_weight=1.0)


def test_zero_variance_returns_handled_cleanly() -> None:
    returns = np.zeros((20, 3), dtype=np.float64)
    res = optimize_portfolio(["A", "B", "C"], returns, risk_level=0.10, max_weight=0.5)
    assert np.isclose(sum(res.weights.values()), 1.0, atol=1e-8)
    assert res.annual_volatility == 0.0


# ---------------------------------------------------------------------------
# Numerical failure tests (must raise OptimizationNumericalError, NOT 422)
# ---------------------------------------------------------------------------


def test_gmv_solver_failure_raises_numerical_error(real_dataset) -> None:
    failed = OptimizeResult(x=np.zeros(12), success=False, status=8, message="Simulated failure")
    with patch("app.services.optimizer._solve_slsqp", return_value=failed):
        with pytest.raises(OptimizationNumericalError) as exc_info:
            optimize_portfolio(real_dataset.tickers, real_dataset.returns, 0.15, 0.15)
        assert exc_info.value.details["stage"] == "gmv"


def test_stage2_solver_failure_raises_numerical_error(real_dataset) -> None:
    gmv_ok = OptimizeResult(
        x=np.full(12, 1.0 / 12.0), success=True, status=0, message="OK"
    )
    stage2_fail = OptimizeResult(
        x=np.full(12, 1.0 / 12.0), success=False, status=9, message="Iteration limit"
    )
    with patch("app.services.optimizer._solve_slsqp", side_effect=[gmv_ok, stage2_fail]):
        with pytest.raises(OptimizationNumericalError) as exc_info:
            optimize_portfolio(real_dataset.tickers, real_dataset.returns, 0.50, 0.15)
        assert exc_info.value.details["stage"] == "max_return"


def test_post_verification_catches_silent_constraint_violation(real_dataset) -> None:
    gmv_ok = OptimizeResult(
        x=np.full(12, 1.0 / 12.0), success=True, status=0, message="OK"
    )
    # Solver claims success=True, but returned weights sum to 1.5 (violates sum=1)
    bad_solution = OptimizeResult(
        x=np.full(12, 1.5 / 12.0), success=True, status=0, message="OK"
    )
    with patch("app.services.optimizer._solve_slsqp", side_effect=[gmv_ok, bad_solution]):
        with pytest.raises(OptimizationNumericalError):
            optimize_portfolio(real_dataset.tickers, real_dataset.returns, 0.50, 0.15)
