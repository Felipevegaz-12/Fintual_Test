"""CSV parsing and strict validation for daily asset returns.

Data handling policy (explicit and non-silent):
1. Returns are used strictly as provided in the input CSV without dividend
   adjustments. This loader does not assume or verify whether the series
   represent price returns or total returns.
2. Only a leading first data row that is completely empty across all asset
   columns (the standard artifact produced by ``DataFrame.pct_change()``) is
   removed, and that removal is explicitly recorded in ``LoadedReturns`` and
   logged.
3. Any other missing values (partial NaNs on any date, or empty rows after
   row 1) are explicitly rejected with ``InvalidCSVError`` rather than being
   silently dropped or imputed, to avoid distorting return and covariance
   estimates without the caller's knowledge.
"""

from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.core.exceptions import InvalidCSVError

logger = logging.getLogger(__name__)

DATE_COLUMN_NAMES = frozenset(
    {"", "date", "dates", "fecha", "fechas", "timestamp", "time", "index"}
)
MIN_OBSERVATIONS = 2


@dataclass(frozen=True)
class LoadedReturns:
    """Validated return matrix and explicit metadata from CSV loading."""

    tickers: list[str]
    returns: np.ndarray  # Shape: (T, N), float64
    dates: list[str] | None
    dropped_leading_empty_row: bool

    @property
    def n_observations(self) -> int:
        return int(self.returns.shape[0])

    @property
    def n_assets(self) -> int:
        return int(self.returns.shape[1])


def _decode_csv_bytes(content: bytes) -> str:
    if not content or not content.strip():
        raise InvalidCSVError("El archivo CSV está vacío.")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidCSVError(
            "El archivo CSV no está codificado en UTF-8 válido."
        ) from exc


def _extract_raw_header(text: str) -> list[str]:
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration as exc:
        raise InvalidCSVError("El archivo CSV no contiene encabezados.") from exc

    if not header:
        raise InvalidCSVError("El archivo CSV no contiene columnas.")
    return [col.strip() for col in header]


def _is_date_column(
    col_name: str,
    first_col_series: pd.Series,
    total_columns: int,
) -> bool:
    """Determine whether column 0 represents a date/index column."""
    if total_columns < 2:
        return False

    normalized = col_name.strip().lower()
    if normalized in DATE_COLUMN_NAMES or normalized.startswith("unnamed:"):
        return True

    # If the column cannot be parsed as numeric, check whether it parses as dates.
    non_empty = first_col_series.dropna().astype(str).str.strip()
    non_empty = non_empty[non_empty != ""]
    if non_empty.empty:
        return False

    numeric_attempt = pd.to_numeric(non_empty, errors="coerce")
    if numeric_attempt.notna().all():
        return False

    parsed_dates = pd.to_datetime(non_empty, errors="coerce", format="mixed")
    return bool(parsed_dates.notna().all())


def _validate_dates(date_series: pd.Series) -> list[str]:
    if date_series.isna().any():
        raise InvalidCSVError(
            "La columna de fechas contiene valores vacíos o faltantes."
        )

    raw_dates = date_series.astype(str).str.strip()
    if (raw_dates == "").any():
        raise InvalidCSVError(
            "La columna de fechas contiene valores vacíos o faltantes."
        )

    parsed = pd.to_datetime(raw_dates, errors="coerce", format="mixed")
    if parsed.isna().any():
        bad_examples = raw_dates[parsed.isna()].head(3).tolist()
        raise InvalidCSVError(
            "La columna de fechas contiene valores con formato inválido.",
            details={"invalid_date_examples": bad_examples},
        )

    if parsed.duplicated().any():
        dup_examples = raw_dates[parsed.duplicated()].head(3).tolist()
        raise InvalidCSVError(
            "El archivo CSV contiene fechas duplicadas.",
            details={"duplicate_dates": dup_examples},
        )

    return raw_dates.tolist()


def load_returns_csv(content: bytes) -> LoadedReturns:
    """Parse and strictly validate a CSV file of daily asset returns.

    Args:
        content: Raw bytes of the uploaded CSV file.

    Returns:
        ``LoadedReturns`` containing the float64 return matrix of shape ``(T, N)``,
        the ordered list of tickers, optional date strings, and whether a
        leading completely empty row was dropped.

    Raises:
        InvalidCSVError: If the file is malformed, contains duplicate tickers or
            dates, non-numeric or non-finite values, unallowed missing values,
            or insufficient valid observations.
    """
    text = _decode_csv_bytes(content)
    raw_header = _extract_raw_header(text)

    # Read all columns as strings first to preserve exact raw values for validation
    # and prevent pandas from silently renaming duplicate headers.
    try:
        df_raw = pd.read_csv(
            io.StringIO(text),
            dtype=str,
            keep_default_na=False,
            skip_blank_lines=True,
        )
    except Exception as exc:
        raise InvalidCSVError(
            f"No se pudo parsear el archivo CSV: {exc}"
        ) from exc

    if df_raw.empty:
        raise InvalidCSVError("El archivo CSV no contiene filas de datos.")

    if len(df_raw.columns) != len(raw_header):
        raise InvalidCSVError(
            "El número de columnas de los datos no coincide con el encabezado del CSV."
        )

    # Restore exact stripped headers to detect duplicates reliably.
    has_date_col = _is_date_column(
        raw_header[0], df_raw.iloc[:, 0], total_columns=len(raw_header)
    )

    if has_date_col:
        ticker_names = raw_header[1:]
        date_series = df_raw.iloc[:, 0]
        asset_df_str = df_raw.iloc[:, 1:].copy()
    else:
        ticker_names = raw_header
        date_series = None
        asset_df_str = df_raw.copy()

    if not ticker_names:
        raise InvalidCSVError("El archivo CSV no contiene columnas de activos.")

    if any(t == "" for t in ticker_names):
        raise InvalidCSVError(
            "Se encontraron columnas de activos con encabezado vacío."
        )

    if len(set(ticker_names)) != len(ticker_names):
        seen: set[str] = set()
        duplicates: list[str] = []
        for t in ticker_names:
            if t in seen and t not in duplicates:
                duplicates.append(t)
            seen.add(t)
        raise InvalidCSVError(
            "El archivo CSV contiene encabezados de tickers duplicados.",
            details={"duplicate_tickers": duplicates},
        )

    asset_df_str.columns = ticker_names

    dates: list[str] | None = None
    if date_series is not None:
        dates = _validate_dates(date_series)

    # Normalize empty / explicit NaN markers before numeric conversion.
    cleaned_str = asset_df_str.apply(lambda col: col.str.strip())
    missing_mask = cleaned_str.isin(["", "nan", "NaN", "NAN", "null", "NULL", "None"])

    # Parse all non-missing entries strictly as floats to catch text garbage early.
    numeric_df = pd.DataFrame(index=cleaned_str.index, columns=ticker_names, dtype=float)
    non_numeric_errors: dict[str, list[str]] = {}
    for col in ticker_names:
        col_missing = missing_mask[col]
        parsed_col = pd.to_numeric(cleaned_str[col].mask(col_missing), errors="coerce")
        bad_mask = (~col_missing) & parsed_col.isna()
        if bad_mask.any():
            non_numeric_errors[col] = cleaned_str.loc[bad_mask, col].head(3).tolist()
        numeric_df[col] = parsed_col

    if non_numeric_errors:
        raise InvalidCSVError(
            "El archivo CSV contiene valores no numéricos en columnas de retornos.",
            details={"invalid_values_by_ticker": non_numeric_errors},
        )

    # Explicit rule: remove ONLY the first row if it is completely empty across all tickers.
    dropped_leading_empty_row = False
    if len(numeric_df) > 0 and bool(numeric_df.iloc[0].isna().all()):
        dropped_leading_empty_row = True
        first_date = dates[0] if dates is not None else "row 1"
        logger.info(
            "Removing leading completely empty return row (%s), likely from pct_change().",
            first_date,
        )
        numeric_df = numeric_df.iloc[1:].reset_index(drop=True)
        if dates is not None:
            dates = dates[1:]

    # Reject any remaining missing values (partial NaNs or interior empty rows).
    remaining_na_counts = numeric_df.isna().sum()
    cols_with_na = {
        col: int(count) for col, count in remaining_na_counts.items() if count > 0
    }
    if cols_with_na:
        total_missing = sum(cols_with_na.values())
        raise InvalidCSVError(
            "El archivo CSV contiene valores faltantes parciales o filas vacías "
            "adicionales a la primera fila. No se eliminan ni imputan datos "
            "automáticamente para evitar sesgar los retornos y covarianzas.",
            details={
                "total_missing_cells": total_missing,
                "missing_by_ticker": cols_with_na,
            },
        )

    values = numeric_df.to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise InvalidCSVError(
            "El archivo CSV contiene valores infinitos (inf o -inf)."
        )

    if values.shape[0] < MIN_OBSERVATIONS:
        raise InvalidCSVError(
            f"Se requieren al menos {MIN_OBSERVATIONS} observaciones válidas de "
            f"retornos para estimar la covarianza; se encontraron {values.shape[0]}."
        )

    return LoadedReturns(
        tickers=ticker_names,
        returns=values,
        dates=dates,
        dropped_leading_empty_row=dropped_leading_empty_row,
    )
