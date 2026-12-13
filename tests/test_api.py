"""End-to-end API tests for POST /optimize-portfolio and health endpoints."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.exceptions import OptimizationNumericalError
from app.main import app
from app.services.data_loader import load_returns_csv
from app.services.optimizer import TRADING_DAYS_PER_YEAR, ledoit_wolf_covariance

DATASET_PATH = Path(__file__).resolve().parent.parent / "Dataset" / "returns.csv"
client = TestClient(app)


def test_health_and_root_endpoints() -> None:
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["endpoint"] == "POST /optimize-portfolio"

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200
    assert "text/html" in docs_resp.headers["content-type"]
    assert "cold-start-banner" in docs_resp.text
    assert "El servidor en Render" in docs_resp.text


def test_optimize_portfolio_prompt_curl_example() -> None:
    """Replicates the exact example from the prompt: risk_level=1.0, max_weight=0.15."""
    csv_bytes = DATASET_PATH.read_bytes()
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("returns.csv", csv_bytes, "text/csv")},
        data={"risk_level": "1.0", "max_weight": "0.15"},
    )

    assert response.status_code == 200
    body = response.json()
    assert list(body.keys()) == ["optimal_portfolio"]

    portfolio = body["optimal_portfolio"]
    assert len(portfolio) == 12
    weights = np.array(list(portfolio.values()), dtype=np.float64)
    assert np.isclose(np.sum(weights), 1.0, atol=1e-8)
    assert float(np.min(weights)) >= 0.0
    assert float(np.max(weights)) <= 0.15 + 1e-12


@pytest.mark.parametrize("risk_level", [0.10, 0.12, 0.15])
def test_optimize_portfolio_active_risk_constraint_on_real_dataset(
    risk_level: float,
) -> None:
    csv_bytes = DATASET_PATH.read_bytes()
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("returns.csv", csv_bytes, "text/csv")},
        data={"risk_level": str(risk_level), "max_weight": "0.15"},
    )

    assert response.status_code == 200
    portfolio = response.json()["optimal_portfolio"]
    weights = np.array(list(portfolio.values()), dtype=np.float64)

    loaded = load_returns_csv(csv_bytes)
    cov_ann = ledoit_wolf_covariance(loaded.returns).covariance * TRADING_DAYS_PER_YEAR
    vol = float(np.sqrt(weights @ cov_ann @ weights))

    assert np.isclose(np.sum(weights), 1.0, atol=1e-8)
    assert float(np.min(weights)) >= 0.0
    assert float(np.max(weights)) <= 0.15 + 1e-12
    assert vol <= risk_level + 1e-7


def test_optimize_portfolio_infeasible_risk_returns_422_with_min_risk() -> None:
    csv_bytes = DATASET_PATH.read_bytes()
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("returns.csv", csv_bytes, "text/csv")},
        data={"risk_level": "0.05", "max_weight": "0.15"},
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["error"] == "infeasible_portfolio"
    assert detail["requested_risk_level"] == 0.05
    assert detail["min_achievable_risk"] > 0.05
    assert detail["max_weight"] == 0.15


@pytest.mark.parametrize(
    "risk_level,max_weight",
    [
        ("0.0", "0.15"),
        ("-0.2", "0.15"),
        ("0.2", "0.0"),
        ("0.2", "1.5"),
        ("0.2", "0.05"),  # 12 * 0.05 < 1.0
    ],
)
def test_optimize_portfolio_invalid_parameters_return_422(
    risk_level: str, max_weight: str
) -> None:
    csv_bytes = DATASET_PATH.read_bytes()
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("returns.csv", csv_bytes, "text/csv")},
        data={"risk_level": risk_level, "max_weight": max_weight},
    )

    assert response.status_code == 422
    assert response.json()["detail"]["error"] == "invalid_parameters"


def test_optimize_portfolio_invalid_csv_returns_400() -> None:
    bad_csv = (
        ",AAA,BBB\n"
        "2024-01-02,0.01,\n"
        "2024-01-03,0.02,0.03\n"
    ).encode("utf-8")
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("bad.csv", bad_csv, "text/csv")},
        data={"risk_level": "0.20", "max_weight": "0.60"},
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["error"] == "invalid_csv"
    assert detail["details"]["missing_by_ticker"] == {"BBB": 1}


def test_optimize_portfolio_empty_file_returns_400() -> None:
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("empty.csv", b"", "text/csv")},
        data={"risk_level": "0.20", "max_weight": "0.60"},
    )

    assert response.status_code == 400
    assert response.json()["detail"]["error"] == "invalid_csv"


def test_optimize_portfolio_numerical_failure_returns_500_not_422() -> None:
    csv_bytes = DATASET_PATH.read_bytes()
    with patch(
        "app.api.routes.optimize_portfolio",
        side_effect=OptimizationNumericalError("Simulated solver divergence"),
    ):
        response = client.post(
            "/optimize-portfolio",
            files={"file": ("returns.csv", csv_bytes, "text/csv")},
            data={"risk_level": "0.15", "max_weight": "0.15"},
        )

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["error"] == "optimization_numerical_error"
    assert "Simulated solver divergence" in detail["message"]


def test_optimize_portfolio_missing_required_form_fields_returns_422() -> None:
    csv_bytes = DATASET_PATH.read_bytes()
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("returns.csv", csv_bytes, "text/csv")},
        data={"risk_level": "0.15"},  # Missing max_weight
    )
    assert response.status_code == 422
