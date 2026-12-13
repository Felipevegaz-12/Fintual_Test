"""Unit tests for CSV return loading and strict validation."""

from pathlib import Path

import numpy as np
import pytest

from app.core.exceptions import InvalidCSVError
from app.services.data_loader import load_returns_csv

DATASET_PATH = Path(__file__).resolve().parent.parent / "Dataset" / "returns.csv"


def test_load_real_dataset_returns_csv() -> None:
    content = DATASET_PATH.read_bytes()
    loaded = load_returns_csv(content)

    assert loaded.n_assets == 12
    assert loaded.n_observations == 501
    assert loaded.dropped_leading_empty_row is True
    assert loaded.dates is not None
    assert loaded.dates[0] == "2023-05-16"
    assert loaded.dates[-1] == "2025-05-14"
    assert loaded.tickers[0] == "SPY US Equity"
    assert loaded.tickers[-1] == "CEMB US Equity"
    assert loaded.returns.dtype == np.float64
    assert np.isfinite(loaded.returns).all()


def test_load_csv_without_leading_empty_row() -> None:
    csv_bytes = (
        "Date,AAA,BBB\n"
        "2024-01-02,0.01,-0.005\n"
        "2024-01-03,0.02,0.004\n"
        "2024-01-04,-0.01,0.001\n"
    ).encode("utf-8")

    loaded = load_returns_csv(csv_bytes)

    assert loaded.tickers == ["AAA", "BBB"]
    assert loaded.n_observations == 3
    assert loaded.dropped_leading_empty_row is False
    assert loaded.dates == ["2024-01-02", "2024-01-03", "2024-01-04"]


def test_load_csv_without_date_column() -> None:
    csv_bytes = (
        "AAA,BBB\n"
        "0.01,-0.005\n"
        "0.02,0.004\n"
    ).encode("utf-8")

    loaded = load_returns_csv(csv_bytes)

    assert loaded.tickers == ["AAA", "BBB"]
    assert loaded.n_observations == 2
    assert loaded.dates is None
    assert loaded.dropped_leading_empty_row is False


def test_reject_partial_missing_values_explicitly() -> None:
    csv_bytes = (
        ",AAA,BBB\n"
        "2024-01-01,,\n"
        "2024-01-02,0.01,\n"
        "2024-01-03,0.02,0.004\n"
    ).encode("utf-8")

    with pytest.raises(InvalidCSVError) as exc_info:
        load_returns_csv(csv_bytes)

    assert "faltantes parciales" in exc_info.value.message
    assert exc_info.value.details["missing_by_ticker"] == {"BBB": 1}


def test_reject_second_completely_empty_row() -> None:
    csv_bytes = (
        ",AAA,BBB\n"
        "2024-01-01,,\n"
        "2024-01-02,0.01,0.005\n"
        "2024-01-03,,\n"
        "2024-01-04,0.02,0.004\n"
    ).encode("utf-8")

    with pytest.raises(InvalidCSVError) as exc_info:
        load_returns_csv(csv_bytes)

    assert exc_info.value.details["total_missing_cells"] == 2


def test_reject_empty_file() -> None:
    with pytest.raises(InvalidCSVError):
        load_returns_csv(b"")


def test_reject_non_utf8_bytes() -> None:
    with pytest.raises(InvalidCSVError):
        load_returns_csv(b"\xff\xfe\x00\x01")


def test_reject_duplicate_tickers() -> None:
    csv_bytes = (
        ",AAA,AAA\n"
        "2024-01-02,0.01,0.02\n"
        "2024-01-03,0.02,0.03\n"
    ).encode("utf-8")

    with pytest.raises(InvalidCSVError) as exc_info:
        load_returns_csv(csv_bytes)

    assert exc_info.value.details["duplicate_tickers"] == ["AAA"]


def test_reject_duplicate_dates() -> None:
    csv_bytes = (
        ",AAA,BBB\n"
        "2024-01-02,0.01,0.02\n"
        "2024-01-02,0.02,0.03\n"
    ).encode("utf-8")

    with pytest.raises(InvalidCSVError) as exc_info:
        load_returns_csv(csv_bytes)

    assert "fechas duplicadas" in exc_info.value.message


def test_reject_non_numeric_values() -> None:
    csv_bytes = (
        ",AAA,BBB\n"
        "2024-01-02,0.01,abc\n"
        "2024-01-03,0.02,0.03\n"
    ).encode("utf-8")

    with pytest.raises(InvalidCSVError) as exc_info:
        load_returns_csv(csv_bytes)

    assert "BBB" in exc_info.value.details["invalid_values_by_ticker"]


def test_reject_infinite_values() -> None:
    csv_bytes = (
        ",AAA,BBB\n"
        "2024-01-02,0.01,inf\n"
        "2024-01-03,0.02,0.03\n"
    ).encode("utf-8")

    with pytest.raises(InvalidCSVError):
        load_returns_csv(csv_bytes)


def test_reject_insufficient_observations() -> None:
    csv_bytes = (
        ",AAA,BBB\n"
        "2024-01-01,,\n"
        "2024-01-02,0.01,0.02\n"
    ).encode("utf-8")

    with pytest.raises(InvalidCSVError) as exc_info:
        load_returns_csv(csv_bytes)

    assert "al menos 2 observaciones" in exc_info.value.message
