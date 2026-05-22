# Rerun Guide After Red-Team Fixes

This note explains which analyses should be rerun after the fixes for review
findings 1, 2, 3, 4, 6, and 7.

## Assumptions

- The canonical empirical sample is the USDC-WETH 0.05% Uniswap v3 pool from
  `2023-01-01T00:00:00Z` through `2023-12-31T23:59:59Z`.
- The canonical fee tier is `--fee-bps 5`.
- Existing files in `mev_out/` may have been produced before the pagination and
  reverse-backrun target fixes.
- Long network/RPC jobs should be run in the `main` conda environment.

## What Changed

The modifications affect the rerun plan in different ways:

| Finding | Change | Rerun implication |
|---|---|---|
| 1 | Subgraph pagination no longer mixes `orderBy: timestamp` with `id_gt`. | Full event refetch is recommended if current event CSVs came from `scripts/data_fetch.py`. |
| 2 | README/slides now state the 2023 UTC window explicitly. | Use explicit `--start-ts` and `--end-ts`; no analysis-only rerun is needed. |
| 3 | Public report assets now prefer canonical `_5.csv` outputs. | Rebuild report assets after regenerating `mev_out/*_5.csv`. |
| 4 | Origin/gas checkpoint resume no longer skips pending hashes. | Rerun origin/gas enrichment only if current enriched files may have been resumed after interruption. |
| 6 | Reverse-backrun `near_target` is now direction-aware. | Regenerate reverse-backrun outputs and every downstream table/figure using them. |
| 7 | Standalone slippage fetcher accepts canonical `Swap` rows. | Rerun slippage extraction only if `slippage.csv` was produced by the standalone fetcher from canonical event CSVs. |

## Recommended Full Rerun

Use this path when you want the paper/report outputs to reflect all fixes. This
is the conservative option because finding 1 can affect upstream event
completeness and therefore all downstream MEV detections.

Set endpoint environment variables first:

```bash
export UNIV3_GRAPH_URL="https://your-graph-endpoint"
export MEV_RPC_URLS="https://rpc-1 https://rpc-2"
```

Fetch the 2023 event stream with fresh output and checkpoint paths:

```bash
conda run -n main python scripts/data_fetch.py \
  --start-ts 2023-01-01T00:00:00Z \
  --end-ts 2023-12-31T23:59:59Z \
  --out-csv data/raw/univ3_usdc_weth_05_2023_refetch.csv \
  --checkpoint data/checkpoints/univ3_usdc_weth_05_2023_refetch.json
```

Fill missing origins if needed. The subgraph usually provides `origin`, but this
step is useful if any rows are missing it or if you want RPC-based confirmation:

```bash
conda run -n main python scripts/add_origin.py \
  --in data/raw/univ3_usdc_weth_05_2023_refetch.csv \
  --out data/processed/univ3_pool_events_with_origin_2023_refetch.csv \
  --checkpoint data/checkpoints/origin_2023_refetch.json
```

For the remaining commands, use the most complete event CSV you have. The
examples below assume the origin-enriched output from the previous step. If you
skip origin enrichment, replace
`data/processed/univ3_pool_events_with_origin_2023_refetch.csv` with
`data/raw/univ3_usdc_weth_05_2023_refetch.csv`.

Regenerate canonical MEV tidy outputs. The recompute flags are important because
the existing `_5.csv` outputs may already exist:

```bash
conda run -n main python scripts/mev_collect.py \
  --in data/processed/univ3_pool_events_with_origin_2023_refetch.csv \
  --outdir mev_out \
  --fee-bps 5 \
  --recompute_jit \
  --recompute_sand \
  --recompute_br
```

If the gas/net-profit analysis is part of the reported results, enrich gas on
the same refetched event dataset:

```bash
conda run -n main python scripts/add_gas.py \
  --in data/processed/univ3_pool_events_with_origin_2023_refetch.csv \
  --out data/processed/univ3_pool_events_with_gas_2023_refetch.csv \
  --checkpoint data/checkpoints/gas_2023_refetch.json
```

If slippage coverage is reported and `mev_out/slippage.csv` came from the
standalone fetcher, regenerate it from the refetched event CSV:

```bash
conda run -n main python scripts/fetch_slippage_from_tx.py \
  --csv data/processed/univ3_pool_events_with_origin_2023_refetch.csv \
  --out mev_out/slippage.csv
```

Then rerun the downstream Section 3 analyses. Skip
`section3_net_profit_after_gas.py` if you did not run gas enrichment:

```bash
conda run -n main python scripts/section3_empirical_simple.py
conda run -n main python scripts/section3_empirical.py
conda run -n main python scripts/section3_alpha_distribution.py --fee-bps 5
conda run -n main python scripts/section3_event_level_theory_vs_realized.py --fee-bps 5
conda run -n main python scripts/section3_tick_crossing_diagnostics.py \
  --fee-bps 5 \
  --state-csv data/processed/univ3_pool_events_with_origin_2023_refetch.csv
conda run -n main python scripts/section3_slippage_coverage.py \
  --fee-bps 5 \
  --event-csv data/processed/univ3_pool_events_with_origin_2023_refetch.csv
conda run -n main python scripts/section3_complete_parameter_profit_comparison.py \
  --event-level mev_out/section3_event_level_theory_vs_realized.csv \
  --slippage-event mev_out/section3_slippage_event_level.csv
conda run -n main python scripts/section3_net_profit_after_gas.py \
  --fee-bps 5 \
  --in-fullgas data/processed/univ3_pool_events_with_gas_2023_refetch.csv
conda run -n main python scripts/section3_complete_parameter_net_profit.py \
  --complete-comparison mev_out/section3_complete_parameter_profit_comparison.csv \
  --gas mev_out/section3_net_profit_after_gas.csv
conda run -n main python scripts/section3_extension_figures.py
```

If you skipped origin enrichment, replace
`data/processed/univ3_pool_events_with_origin_2023_refetch.csv` with
`data/raw/univ3_usdc_weth_05_2023_refetch.csv` in the two commands above.

Finally rebuild the public report assets:

```bash
conda run -n main python docs/scripts/build_report_assets.py
```

If the regenerated counts differ from the current embedded table in
`docs/index.md`, update that table to match `docs/assets/tables/summary_metrics.md`.

## Smaller Rerun If You Trust The Event CSV

If you know the current event CSV was not affected by the old subgraph
pagination bug, you can skip the expensive refetch. In that case the required
rerun is mainly finding 6:

```bash
conda run -n main python scripts/mev_collect.py \
  --fee-bps 5 \
  --recompute_br

conda run -n main python scripts/section3_empirical_simple.py
conda run -n main python scripts/section3_empirical.py
conda run -n main python scripts/section3_event_level_theory_vs_realized.py --fee-bps 5
conda run -n main python scripts/section3_slippage_coverage.py --fee-bps 5
conda run -n main python scripts/section3_complete_parameter_profit_comparison.py
conda run -n main python scripts/section3_tick_crossing_diagnostics.py --fee-bps 5
conda run -n main python scripts/section3_net_profit_after_gas.py --fee-bps 5
conda run -n main python scripts/section3_complete_parameter_net_profit.py
conda run -n main python scripts/section3_extension_figures.py
conda run -n main python docs/scripts/build_report_assets.py
```

Rerun `scripts/fetch_slippage_from_tx.py` only if the previous slippage file was
empty or incomplete because canonical `eventType == "Swap"` rows were ignored.

## Validation Checks

After rerunning, run the local smoke checks:

```bash
conda run -n main python -m pytest
conda run -n main python -m py_compile scripts/*.py docs/scripts/build_report_assets.py
```

Check the regenerated summary table:

```bash
cat docs/assets/tables/summary_metrics.md
```

The table should list canonical input files:

- `mev_out/jit_cycles_tidy_5.csv`
- `mev_out/sandwich_attacks_tidy_5.csv`
- `mev_out/reverse_backruns_tidy_5.csv`

## Outputs Most Likely To Change

- `data/raw/univ3_usdc_weth_05_2023_refetch.csv`
- `data/processed/univ3_pool_events_with_origin_2023_refetch.csv`
- `data/processed/univ3_pool_events_with_gas_2023_refetch.csv`
- `mev_out/jit_cycles_tidy_5.csv`
- `mev_out/sandwich_attacks_tidy_5.csv`
- `mev_out/sandwich_attacks_tidy_self_funded_5.csv`
- `mev_out/reverse_backruns_tidy_5.csv`
- `mev_out/section3_*.csv`
- `mev_out/section3_*.png`
- `mev_out/section3_*.pdf`
- `mev_out/slippage.csv`, if regenerated
- `docs/assets/tables/summary_metrics.csv`
- `docs/assets/tables/summary_metrics.md`
- `docs/assets/tables/top_origins.csv`
