"""
Schema and missing-value helpers shared across pipeline stages.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import pandas as pd


class SchemaError(ValueError):
    """Raised when a dataset does not satisfy the expected schema."""


def first_present(columns: Iterable[str], *candidates: str) -> Optional[str]:
    """
    Return the first candidate column present in an iterable of columns.

    Parameters
    ----------
    columns:
        Iterable of available column names.
    *candidates:
        Candidate column names in preference order.

    Returns
    -------
    str | None
        First matching candidate, else `None`.

    Notes
    -----
    This is useful for compatibility with legacy datasets that used slightly
    different column names.

    Examples
    --------
    >>> first_present(['a', 'b'], 'x', 'b')
    'b'
    """
    present = set(columns)
    for candidate in candidates:
        if candidate in present:
            return candidate
    return None


def require_columns(df: pd.DataFrame, required: Sequence[str], *, dataset_name: str) -> None:
    """
    Validate that a dataframe contains all required columns.

    Parameters
    ----------
    df:
        DataFrame to validate.
    required:
        Column names that must be present.
    dataset_name:
        Human-readable dataset label used in the error message.

    Returns
    -------
    None

    Notes
    -----
    Missing columns raise `SchemaError` with a message suitable for CLI users.

    Examples
    --------
    >>> require_columns(pd.DataFrame({'a': [1]}), ['a'], dataset_name='demo')
    """
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise SchemaError(
            f"{dataset_name} is missing required columns: {', '.join(missing)}. "
            "Check that you are using the output of the expected upstream script."
        )


def ensure_columns(df: pd.DataFrame, columns: Sequence[str], *, fill_value=None) -> pd.DataFrame:
    """
    Ensure a dataframe contains the requested columns.

    Parameters
    ----------
    df:
        DataFrame to update.
    columns:
        Column names that should exist.
    fill_value:
        Value assigned to columns that are added.

    Returns
    -------
    pandas.DataFrame
        The same dataframe object with missing columns inserted.

    Notes
    -----
    The function mutates the provided dataframe for convenience and returns it
    to support chaining.

    Examples
    --------
    >>> out = ensure_columns(pd.DataFrame({'a': [1]}), ['a', 'b'])
    >>> 'b' in out.columns
    True
    """
    for column in columns:
        if column not in df.columns:
            df[column] = fill_value
    return df


def canonical_missing_text_mask(series: pd.Series) -> pd.Series:
    """
    Identify missing text-like values using a consistent policy.

    Parameters
    ----------
    series:
        Pandas series containing text-like data.

    Returns
    -------
    pandas.Series
        Boolean mask equal to `True` where values should be treated as missing.

    Notes
    -----
    Empty strings and common stringified null markers (`'none'`, `'nan'`) are
    treated as missing.

    Examples
    --------
    >>> canonical_missing_text_mask(pd.Series(['', 'x'])).tolist()
    [True, False]
    """
    if series.dtype == object:
        normalized = series.astype(str).str.strip().str.lower()
        return series.isna() | (normalized == "") | normalized.isin(["none", "nan"])
    return series.isna()


def canonical_missing_numeric_mask(series: pd.Series, *, zero_is_missing: bool = False) -> pd.Series:
    """
    Identify missing numeric values using a consistent policy.

    Parameters
    ----------
    series:
        Pandas series containing numeric-like data.
    zero_is_missing:
        Whether zero should also be treated as missing.

    Returns
    -------
    pandas.Series
        Boolean mask equal to `True` where values should be treated as missing.

    Notes
    -----
    Object-typed series are coerced with `pandas.to_numeric(errors='coerce')`.

    Examples
    --------
    >>> canonical_missing_numeric_mask(pd.Series([0, 1]), zero_is_missing=True).tolist()
    [True, False]
    """
    if pd.api.types.is_numeric_dtype(series):
        mask = series.isna()
        return mask | (series == 0) if zero_is_missing else mask

    coerced = pd.to_numeric(series, errors="coerce")
    mask = coerced.isna()
    return mask | (coerced == 0) if zero_is_missing else mask
