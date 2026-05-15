# Remaining Work From Original Rerun Plan

## Goal

Clarify what remains from the original MEV rerun plan after the gas enrichment, net-profit downstream, slippage coverage rerun, report/figure rebuild, and paper text updates.

## Current context / assumptions

- Original preserved plan items were:
  1. `run-gas`: enrich gas on external output and verify file/schema/rows.
  2. `run-net-profit`: run downstream net-profit using external gas.
  3. `run-slippage`: run slippage fetch/coverage using external output if possible.
  4. `finalize`: rebuild report/downstream finals and summarize git status/verifications.
- Current verified state from the resumed run:
  - Controlled gas enrichment completed at `/mnt/external/MEV_analysis/data/processed/section3_controlled_txs_with_gas.csv` with 346,855 rows and no missing gas fields.
  - Net-profit output completed at `/mnt/external/MEV_analysis/mev_out/section3_net_profit_after_gas.csv` with 325,738 rows and full gas coverage.
  - Slippage coverage artifacts were regenerated at:
    - `/mnt/external/MEV_analysis/mev_out/section3_slippage_event_level.csv`
    - `/mnt/external/MEV_analysis/mev_out/section3_slippage_coverage_summary.csv`
  - Full slippage decoding was not completed; only a 20-row smoke test exists at `/mnt/external/MEV_analysis/tmp/section3_victim_slippage_smoke20.csv`.
  - Report figures/tables and `paper/mev_corrected.tex` were updated; `paper/mev_profit_bounds.tex` was also patched with the new gas figures and compiled successfully.
- Read-only git status check for the most relevant paths shows:
  - modified: `paper/mev_corrected.tex`
  - modified: `scripts/fetch_slippage_from_tx.py`
  - modified: `scripts/section3_slippage_coverage.py`
  - untracked: `paper/mev_profit_bounds.tex`

## Short answer

Mostly yes: the only substantive scientific/data item left from the original plan is full slippage decoding, if we want actual finite calldata-implied slippage values rather than a coverage-only diagnostic.

There are also housekeeping/finalization items, but they are not new analysis:

- decide whether to accept coverage-only slippage in the paper/report,
- optionally make the slippage decoder robust enough for a full 325k-tx run,
- clean/curate git status before committing or packaging results,
- decide whether `paper/mev_profit_bounds.tex` should be tracked.

## Proposed approach

Treat remaining work in two tracks:

1. Required finalization if coverage-only slippage is acceptable.
2. Optional/extended slippage decoding if finite event-level slippage estimates are required.

## Step-by-step plan

### A. If coverage-only slippage is acceptable

1. Confirm that the paper text consistently states that calldata slippage is coverage-only.
   - Check:
     - `paper/mev_corrected.tex`
     - `paper/mev_profit_bounds.tex`
     - `docs/index.md`
     - `slides/deck.md` if slides are part of the deliverable.
2. Confirm stale gas subset claims are gone.
   - Search for:
     - `95.9`
     - `2,719`
     - `gas-enriched subset`
     - old gas medians such as `2.46\times10^{-7}` and `89.8\%`.
3. Decide which generated artifacts should be committed or left ignored.
   - Likely source files to commit:
     - scripts changed for resumability/RPC behavior/tests.
     - report/paper prose updates.
     - curated paper figures under `paper/figures_st_app/` if the paper depends on them.
   - Likely not to commit:
     - large external CSVs under `/mnt/external/MEV_analysis/...`.
     - transient LaTeX build artifacts.
     - temporary smoke files under `/mnt/external/MEV_analysis/tmp/`.
4. Run final validation:
   - `conda run -n main python -m py_compile scripts/*.py docs/scripts/build_report_assets.py`
   - `conda run -n main python -m pytest tests -q`
   - `latexmk -pdf -interaction=nonstopmode -halt-on-error paper/mev_corrected.tex` or run from `paper/` as appropriate.
   - `latexmk -pdf -interaction=nonstopmode -halt-on-error paper/mev_profit_bounds.tex` if that file is part of the final deliverable.
5. Produce final git summary and commit-ready checklist.

### B. If full slippage decoding is required

1. Do not use the current public-RPC full run naively.
   - Current smoke test showed finite values can be decoded, but also rate limits and many unsupported/non-found transactions.
   - A full 325k-tx run without checkpoint/resume is risky.
2. Add or use a resumable slippage decoder path.
   - Needed capabilities:
     - checkpoint processed tx hashes,
     - append or periodically save partial results,
     - retry/backoff on 429 and transient RPC errors,
     - endpoint filtering for historical `eth_call`/Quoter support,
     - post-run finite/error-rate summary.
3. Run a larger staged sample before full population.
   - Example stages: 500 tx, 5,000 tx, then full run only if finite/error rates are reasonable.
4. If full decoding succeeds, rerun coverage with the populated decoder output:
   - `scripts/section3_slippage_coverage.py --run-decoder` or equivalent staged pipeline.
5. Regenerate dependent figures/report text.
   - Update any claim from coverage-only to subsample/full-population only if coverage justifies it.

## Files likely to change if continuing

If only final cleanup:

- `paper/mev_corrected.tex`
- `paper/mev_profit_bounds.tex`
- possibly `docs/index.md`
- possibly `slides/deck.md`
- no new data pipeline code required.

If full slippage decoding is pursued:

- `scripts/fetch_slippage_from_tx.py`
- possibly `scripts/section3_slippage_coverage.py`
- tests such as:
  - `tests/test_fetch_slippage_from_tx.py`
  - `tests/test_section3_slippage_coverage.py`
- generated outputs under `/mnt/external/MEV_analysis/mev_out/`.

## Tests / validation

Minimum validation for finalization:

```bash
conda run -n main python -m py_compile scripts/*.py docs/scripts/build_report_assets.py
conda run -n main python -m pytest tests -q
cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error mev_corrected.tex
cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error mev_profit_bounds.tex
```

Additional validation for full slippage decoding:

- CSV row counts:
  - decoder input rows,
  - decoder output rows,
  - finite `slippage_bps` count,
  - error-class distribution.
- Coverage summary checks:
  - `decoded_unique_txs`,
  - `finite_slippage_unique_txs`,
  - `finite_unique_tx_coverage`,
  - `coverage_decision`.
- Confirm paper/report wording matches actual coverage thresholds.

## Risks, tradeoffs, and open questions

- Main risk: full slippage decoding over public RPC is rate-limited and not currently robust enough for a reliable one-shot full run.
- Scientific tradeoff: coverage-only slippage is conservative and already supported; finite slippage claims require more engineering and better RPC infrastructure.
- Open question: is coverage-only slippage acceptable for the final paper/report, or is an actual decoded subsample/full-population slippage distribution required?
- Open question: should `paper/mev_profit_bounds.tex` be tracked as the canonical paper file, or is `paper/mev_corrected.tex` still the primary source?
