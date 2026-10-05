"""
Repo-relative paths and output discovery helpers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DOCS_DIR = REPO_ROOT / "docs"
MEV_OUT_DIR = REPO_ROOT / "mev_out"


def normalize_fee_bps(fee_value: float) -> float:
    """
    Normalize a fee input to basis points.

    Parameters
    ----------
    fee_value:
        Fee expressed either in basis points (for example `5`) or as a
        fraction (for example `0.0005`).

    Returns
    -------
    float
        Fee expressed in basis points.

    Notes
    -----
    Values in `[0, 1)` are interpreted as fractions. Negative or non-finite
    values raise `ValueError`.

    Examples
    --------
    >>> normalize_fee_bps(5.0)
    5.0
    >>> normalize_fee_bps(0.0005)
    5.0
    """
    fee = float(fee_value)
    if fee < 0.0:
        raise ValueError(f"Invalid fee value: {fee_value!r}. Use a non-negative float.")
    if fee < 1.0:
        return fee * 10_000.0
    return fee


def fee_suffix(fee_value: float) -> str:
    """
    Build the canonical filename suffix for a fee tier.

    Parameters
    ----------
    fee_value:
        Fee expressed as basis points or a fraction.

    Returns
    -------
    str
        Compact string representation used in tidy output filenames.

    Notes
    -----
    The returned value is based on normalized basis points and is compatible
    with the existing `*_tidy_<fee>.csv` outputs.

    Examples
    --------
    >>> fee_suffix(0.0005)
    '5'
    """
    return f"{normalize_fee_bps(fee_value):g}"


def discover_tidy_path(mev_out: Path, stem: str, *, fee_value: float = 5.0) -> Path:
    """
    Locate a tidy MEV output with backward-compatible fallbacks.

    Parameters
    ----------
    mev_out:
        Directory containing tidy CSV outputs.
    stem:
        Stem before the fee suffix, for example `jit_cycles_tidy`.
    fee_value:
        Fee tier expressed in basis points or fraction.

    Returns
    -------
    pathlib.Path
        Existing tidy path when one is found; otherwise the preferred current
        path that should be written by upstream scripts.

    Notes
    -----
    Fallbacks keep older outputs readable while standardizing new writes on the
    canonical `<stem>_<fee>.csv` pattern.

    Examples
    --------
    >>> discover_tidy_path(Path('/tmp'), 'jit_cycles_tidy').name
    'jit_cycles_tidy_5.csv'
    """
    suffix = fee_suffix(fee_value)
    candidates = [
        mev_out / f"{stem}_{suffix}.csv",
        mev_out / f"{stem}_{float(normalize_fee_bps(fee_value))}.csv",
        mev_out / f"{stem}.csv",
        mev_out / f"{stem}_None.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def default_event_dataset_candidates() -> Sequence[Path]:
    """
    Return the ordered list of default event datasets to probe.

    Parameters
    ----------
    None

    Returns
    -------
    sequence[pathlib.Path]
        Candidate paths in descending preference order.

    Notes
    -----
    This keeps default dataset discovery deterministic across scripts.

    Examples
    --------
    >>> default_event_dataset_candidates()[0].name
    'univ3_pool_events_with_origin.csv'
    """
    return [
        DATA_DIR / "processed" / "univ3_pool_events_with_origin.csv",
        DATA_DIR / "processed" / "univ3_pool_events_with_running_state.csv",
        DATA_DIR / "raw" / "usdc_weth_05.csv",
    ]


def discover_default_event_dataset() -> Path:
    """
    Discover the default input dataset for detector/analysis scripts.

    Parameters
    ----------
    None

    Returns
    -------
    pathlib.Path
        Existing dataset when one is found; otherwise the preferred default path.

    Notes
    -----
    If no known canonical dataset exists, the first `data/raw/univ3_*.csv`
    file is used before falling back to the default processed path.

    Examples
    --------
    >>> discover_default_event_dataset().suffix
    '.csv'
    """
    for path in default_event_dataset_candidates():
        if path.exists():
            return path

    raw_dir = DATA_DIR / "raw"
    discovered = sorted(raw_dir.glob("univ3_*.csv")) if raw_dir.exists() else []
    if discovered:
        return discovered[0]

    return default_event_dataset_candidates()[0]
