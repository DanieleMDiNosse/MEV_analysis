# MEV_analysis
Maximal Extractable Value theoretical and empirical analysis (Uniswap v3 focus).

Maintained manuscript:
- `paper/mev_review_humanized_corrected.tex`
- `paper/bibliography.bib`
- The two included PDFs under `paper/figures_st_app/`.

The repository is manuscript-centred. The older website, slides, notebook and
Section 3 extensions are recoverable from checkpoint commit
`0f2bd9eefbdd2238abda529748e564d486158466`; see `REMOVABLE_FILES.md`.

Main scripts:
- `scripts/data_fetch.py` (fetch pool events + running state)
- `scripts/mev_collect.py` (detect MEV patterns + compute theory fields)
- `scripts/add_origin.py` (optional origin enrichment)
- `scripts/add_gas.py` and `scripts/fetch_slippage_from_tx.py` (retained optional enrichment)

## Data fetching architecture

`scripts/data_fetch.py` uses a **subgraph-first** strategy:

1. The Uniswap v3 subgraph provides the canonical event stream (Swap/Mint/Burn),
   including timestamps, amounts, ticks, sqrtPriceX96, and `origin`.
2. RPC calls (`eth_getLogs`) are used **only** for `Swap.liquidity` (active
   liquidity after each swap), which the subgraph does not reliably expose.
3. Gas fields (`gasUsed`, `gasPrice`, `effectiveGasPrice`) are left empty by
   default; enrich later with `scripts/add_gas.py`.

Reliability features:
- **Quarantine-aware RPC** (`scripts/quarantined_rpc.py`): endpoints that return
  HTTP 429 / `Retry-After` are quarantined and skipped until the cooldown expires.
  Rate-limit errors are distinguished from range-too-large errors so that
  range-splitting is only applied when useful.
- **Checkpoint-based resume**: progress is saved atomically to a JSON checkpoint
  after each flush; re-running the same command resumes from where it left off.
- **Progress output**: all stages (subgraph init, RPC fetches, streaming, flushing)
  print progress with `flush=True` so output is visible even in buffered environments.

Configuration (no secrets in repo):
- `UNIV3_GRAPH_URL` or `--graph-url`: subgraph GraphQL endpoint
- `MEV_RPC_URLS` or `--rpc-urls`: space-separated RPC endpoints (for failover)
- `WEB3_PROVIDER_URI`: single RPC endpoint fallback

## Empirical pipeline (calendar-year 2023, fee tier = 5 bps)

Preserve the existing manuscript data and outputs. For a fresh run, set the
endpoint environment variables above and use separate output/checkpoint paths:

```bash
conda run -n main python scripts/data_fetch.py \
  --start-ts 2023-01-01T00:00:00Z \
  --end-ts 2023-12-31T23:59:59Z \
  --out-csv data/raw/manuscript_reproduction_2023.csv \
  --checkpoint data/checkpoints/manuscript_reproduction_2023.json
conda run -n main python scripts/mev_collect.py \
  --in data/raw/manuscript_reproduction_2023.csv \
  --outdir mev_out/manuscript_reproduction_2023 \
  --fee-bps 5 \
  --recompute_jit --recompute_sand --recompute_br
```

- The collector writes `jit_cycles_tidy_5.csv`, `sandwich_attacks_tidy_5.csv`
  and `reverse_backruns_tidy_5.csv` into the selected output directory.
- Use an explicit `--in`: default discovery prefers processed datasets over
  raw/refetched files. If origins are missing, use `scripts/add_origin.py`
  with separate input/output/checkpoint paths before running the collector.
- Repeating the fetch command resumes its checkpoint; use new paths for an
  independent fresh run. Never overwrite the paper's original data snapshot.

### Outstanding reproduction checks

- The two retained external figure PDFs have no identified generator in the
  current source tree. Compilation works from the PDFs, but full figure
  regeneration is not yet documented.
- The paper describes a 1% reverse-back-run near-target window, while the current
  collector defaults to a fee-scaled tolerance. Confirm the exact input snapshot
  and detector settings before replacing the manuscript's reported results.
- `docs/rerun_analysis_after_fixes.md` is retained as a historical provenance
  note, not an executable current workflow: it references retired analyses.

## Validation and manuscript build

```bash
conda run -n main python -m pytest
conda run -n main python -m py_compile scripts/*.py scripts/mev_pipeline/*.py
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error mev_review_humanized_corrected.tex
```

## Repository structure (research-friendly defaults)

- `data/`: local datasets + checkpoints (ignored by git; see `data/README.md`)
- `mev_out/`: local generated results (ignored by git; preserved during cleanup)
- `paper/`: maintained manuscript, bibliography and included figures
- `tests/`: fetching, enrichment, detector and shared-helper regression tests
- `docs/`: retained historical rerun/provenance note
- `scripts/`: runnable analysis/ETL scripts
