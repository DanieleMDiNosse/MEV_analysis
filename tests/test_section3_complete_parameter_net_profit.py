from __future__ import annotations

import numpy as np
import pandas as pd

import section3_complete_parameter_net_profit as net


def test_complete_parameter_net_profit_subtracts_same_gas_from_realized_and_theory():
    complete = pd.DataFrame(
        {
            "bundle_key": ["classical:1", "jit:1"],
            "strategy": ["Classical", "Pure JIT"],
            "block_number": [1, 2],
            "searcher": ["0xsearcher", "0xjit"],
            "complete_parameters": [True, False],
            "gamma_event_min": [0.01, np.nan],
            "gamma_feasible_observed_params": [True, False],
            "realized_profit_per_x0": [5e-6, 2e-6],
            "point_theory_profit_per_x0": [4e-6, 2e-6],
            "gamma_ceiling_profit_per_x0": [6e-6, np.nan],
        }
    )
    gas = pd.DataFrame(
        {
            "bundle_key": ["classical:1", "jit:1"],
            "complete_gas": [True, True],
            "gas_cost_per_x0": [1e-6, 5e-7],
        }
    )

    out = net.build_complete_parameter_net_profit(complete, gas)

    assert out.loc[0, "complete_slippage_gas"] is True or bool(out.loc[0, "complete_slippage_gas"])
    assert out.loc[1, "complete_slippage_gas"] is False or not bool(out.loc[1, "complete_slippage_gas"])
    assert np.isclose(out.loc[0, "realized_net_per_x0"], 4e-6)
    assert np.isclose(out.loc[0, "point_theory_net_per_x0"], 3e-6)
    assert np.isclose(out.loc[0, "gamma_ceiling_net_per_x0"], 5e-6)
    assert np.isclose(out.loc[0, "residual_point_net_per_x0"], 1e-6)
    assert out.loc[0, "realized_net_positive"] is True or bool(out.loc[0, "realized_net_positive"])
    assert out.loc[0, "realized_net_le_gamma_ceiling_net"] is True or bool(
        out.loc[0, "realized_net_le_gamma_ceiling_net"]
    )
    assert np.isnan(out.loc[1, "realized_net_per_x0"])


def test_complete_parameter_net_profit_summary_tracks_intersection_counts():
    complete = pd.DataFrame(
        {
            "bundle_key": ["a", "b", "c"],
            "strategy": ["Classical", "Classical", "Classical"],
            "block_number": [1, 2, 3],
            "searcher": ["s", "s", "s"],
            "complete_parameters": [True, True, False],
            "gamma_event_min": [0.01, 1.0, np.nan],
            "gamma_feasible_observed_params": [True, True, False],
            "realized_profit_per_x0": [3e-6, 4e-6, 5e-6],
            "point_theory_profit_per_x0": [2e-6, 5e-6, 5e-6],
            "gamma_ceiling_profit_per_x0": [4e-6, 8e-6, np.nan],
        }
    )
    gas = pd.DataFrame(
        {
            "bundle_key": ["a", "b", "c"],
            "complete_gas": [True, True, True],
            "gas_cost_per_x0": [1e-6, 1e-6, 1e-6],
        }
    )

    out = net.build_complete_parameter_net_profit(complete, gas)
    summary = net.summarize(out)

    row = summary.iloc[0]
    assert row["n_events"] == 3
    assert row["n_complete_parameters"] == 2
    assert row["n_complete_gas"] == 3
    assert row["n_complete_slippage_gas"] == 2
    assert row["n_finite_effective_gamma"] == 1
    assert row["n_gamma_eq_one"] == 1
    assert row["realized_net_positive_share"] == 1.0
