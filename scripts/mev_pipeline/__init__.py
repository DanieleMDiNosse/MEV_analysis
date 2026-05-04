"""
Shared utilities for the script-first MEV analysis pipeline.

This package keeps the existing repository entrypoints stable while moving
reusable logic out of individual scripts.
"""

from .paths import (
    DOCS_DIR,
    MEV_OUT_DIR,
    REPO_ROOT,
    fee_suffix,
    normalize_fee_bps,
    discover_default_event_dataset,
    discover_tidy_path,
)
from .theory import (
    Q96,
    backrun_opt_profit_base,
    backrun_sigma_min,
    eps_max_under_slippage,
    eps_max_under_slippage_jit,
    evaluate_eps_max_series,
    evaluate_eps_max_series_jit,
    jit_profit_normalized,
    jit_profit_star_normalized,
    mixed_profit_normalized,
    mixed_theta_self,
    price_from_sqrtq96,
    price_impact_x2y,
    price_impact_y2x,
    sandwich_sigma_min,
    sandwich_profit_normalized,
    sandwich_profit_star,
    sigma_star_backrun_vs_jit,
    sqrtp_q96_to_float,
    virtual_xy_from_L_sqrt,
)
from .validation import (
    SchemaError,
    canonical_missing_numeric_mask,
    canonical_missing_text_mask,
    ensure_columns,
    first_present,
    require_columns,
)

__all__ = [
    "DOCS_DIR",
    "MEV_OUT_DIR",
    "Q96",
    "REPO_ROOT",
    "SchemaError",
    "backrun_opt_profit_base",
    "backrun_sigma_min",
    "canonical_missing_numeric_mask",
    "canonical_missing_text_mask",
    "discover_default_event_dataset",
    "discover_tidy_path",
    "ensure_columns",
    "eps_max_under_slippage",
    "eps_max_under_slippage_jit",
    "evaluate_eps_max_series",
    "evaluate_eps_max_series_jit",
    "fee_suffix",
    "first_present",
    "jit_profit_normalized",
    "jit_profit_star_normalized",
    "mixed_profit_normalized",
    "mixed_theta_self",
    "normalize_fee_bps",
    "price_from_sqrtq96",
    "price_impact_x2y",
    "price_impact_y2x",
    "require_columns",
    "sandwich_sigma_min",
    "sandwich_profit_normalized",
    "sandwich_profit_star",
    "sigma_star_backrun_vs_jit",
    "sqrtp_q96_to_float",
    "virtual_xy_from_L_sqrt",
]
