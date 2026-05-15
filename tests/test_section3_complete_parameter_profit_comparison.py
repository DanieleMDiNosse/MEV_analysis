from __future__ import annotations

import numpy as np
import pandas as pd

import section3_complete_parameter_profit_comparison as complete


def test_complete_parameter_join_marks_gamma_feasibility_and_ceiling():
    event_level = pd.DataFrame(
        {
            "bundle_key": ["classical:1", "jit:1"],
            "strategy": ["Classical", "Pure JIT"],
            "block_number": [1, 2],
            "searcher": ["0xsearcher", "0xjit"],
            "comparable": [True, True],
            "sigma_gross": [0.01, 0.02],
            "eps_gross": [0.001, np.nan],
            "alpha": [np.nan, 1.0],
            "r": [0.9995, 0.9995],
            "realized_profit_per_x0": [1e-6, 2e-6],
            "theory_profit_per_x0": [9e-7, 2e-6],
        }
    )
    slippage_event = pd.DataFrame(
        {
            "bundle_key": ["classical:1", "jit:1"],
            "event_any_finite_slippage": [True, True],
            "event_all_finite_slippage": [True, True],
            "gamma_event_min": [0.01, 0.02],
            "coverage_decision": ["subsample_only", "subsample_only"],
            "eps_max_classic_gamma_event": [0.005, np.nan],
            "eps_max_jit_gamma_event": [np.nan, np.nan],
            "sandwich_ceiling_gamma_event": [1.5e-6, np.nan],
        }
    )

    out = complete.build_complete_parameter_comparison(
        event_level,
        slippage_event,
        mixed_grid_n=32,
    )

    assert out["complete_parameters"].tolist() == [True, True]
    assert out["gamma_feasible_observed_params"].tolist() == [True, True]
    assert out.loc[0, "gamma_ceiling_profit_per_x0"] == 1.5e-6
    assert np.isfinite(out.loc[1, "gamma_ceiling_profit_per_x0"])


def test_complete_parameter_join_treats_gamma_one_as_unbounded_cap():
    event_level = pd.DataFrame(
        {
            "bundle_key": ["classical:unbounded"],
            "strategy": ["Classical"],
            "block_number": [1],
            "searcher": ["0xsearcher"],
            "comparable": [True],
            "sigma_gross": [0.02],
            "eps_gross": [0.01],
            "alpha": [np.nan],
            "r": [0.9995],
            "realized_profit_per_x0": [1e-6],
            "theory_profit_per_x0": [9e-7],
        }
    )
    slippage_event = pd.DataFrame(
        {
            "bundle_key": ["classical:unbounded"],
            "event_any_finite_slippage": [True],
            "event_all_finite_slippage": [True],
            "gamma_event_min": [1.0],
            "coverage_decision": ["subsample_only"],
            "eps_max_classic_gamma_event": [np.inf],
            "eps_max_jit_gamma_event": [np.nan],
            "sandwich_ceiling_gamma_event": [np.nan],
        }
    )

    out = complete.build_complete_parameter_comparison(
        event_level,
        slippage_event,
        mixed_grid_n=64,
    )

    assert out.loc[0, "complete_parameters"] is True or bool(out.loc[0, "complete_parameters"])
    assert out.loc[0, "gamma_feasible_observed_params"] is True or bool(
        out.loc[0, "gamma_feasible_observed_params"]
    )
    assert out.loc[0, "gamma_ceiling_profit_per_x0"] > 0.0
