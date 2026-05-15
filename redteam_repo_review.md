# Repo-Wide Red-Team Review

## Verdict

serious issues found

No files were modified during the review. This file exports the review report only.

Balanced effort was maintained: paper/math, scripts/tests, docs/data/report assets, notebooks/slides, and cross-document consistency were covered before ranking findings.

## Coverage Map

- Area: Paper and math
- Files inspected: `paper/mev_corrected.tex`, `paper/mev_revisioned.tex`, `paper/bibliography.bib`, `revisione_matematica_sezione_3.md`
- Review depth: deep
- Notes on anything not inspected: did not visually audit every binary figure.

- Area: Code and empirical pipeline
- Files inspected: `scripts/*.py`, `scripts/mev_pipeline/*.py`, `docs/scripts/build_report_assets.py`, `tests/*.py`
- Review depth: deep for collection/detection/enrichment; baseline for plotting/tests
- Notes on anything not inspected: did not run the full pipeline or network/RPC jobs.

- Area: Docs, data assumptions, notebooks/slides
- Files inspected: `README.md`, `docs/index.md`, `docs/deep-research-report.md`, `docs/section3_empirical_extensions_plan.md`, `data/README.md`, `mev_out/README.md`, notebook metadata/code cells, `slides/deck.md`, selected generated CSVs
- Review depth: baseline to deep for dataset/count consistency

## Findings

### 1. Subgraph pagination can skip events

- Severity: critical
- Location: `scripts/univ3_subgraph_client.py:157`, `scripts/univ3_subgraph_client.py:176`, `scripts/univ3_subgraph_client.py:196`, `scripts/univ3_subgraph_client.py:468`
- Status: confirmed code risk; current generated-output impact not verified
- Issue: Subgraph pages are ordered by `timestamp` but paged with `id_gt`. If entity IDs are not monotone in timestamp order, later events can be skipped.
- Why it matters: Missing events corrupt running liquidity state and downstream MEV detections.
- Suggested fix: page using an ordering-compatible cursor, or order by `id` and sort locally by `(blockNumber, logIndex)`; add a non-monotone-ID fixture test.

### 2. README reproduction window does not match the paper sample

- Severity: high
- Location: `README.md:40`, `scripts/data_fetch.py:77`, `paper/mev_corrected.tex:44`, `slides/deck.md:201`
- Status: confirmed
- Issue: The documented default pipeline fetches `2023-01-01` through `2024-12-31`, while paper/slides claim calendar-year 2023.
- Why it matters: A fresh reproduction from README commands will not reproduce the paper sample.
- Suggested fix: add explicit 2023 `--start-ts` / `--end-ts` to reproduction commands, or relabel the empirical window.

### 3. Public docs mix legacy and canonical output samples

- Severity: high
- Location: `docs/index.md:198`, `docs/assets/tables/summary_metrics.csv:2`, `docs/scripts/build_report_assets.py:271`
- Status: confirmed
- Issue: Public docs report legacy unsuffixed outputs: 18,013 JIT rows and 278,181 reverse back-runs, while current canonical `_5.csv` files have 59 JIT rows and 155 reverse back-runs.
- Why it matters: This changes prevalence and profit-distribution interpretation by orders of magnitude.
- Suggested fix: choose one canonical dataset, regenerate docs assets, and record input filenames/counts.

### 4. Origin/gas enrichment resume can skip pending transactions

- Severity: high
- Location: `scripts/add_origin.py:378`, `scripts/add_gas.py:293`, `scripts/add_gas.py:357`
- Status: confirmed
- Issue: Resume loads only pending hashes but resumes at the old absolute `processed_tx_count`.
- Why it matters: after interruption, pending transactions can be skipped, biasing origin attribution and gas/net-profit diagnostics.
- Suggested fix: resume pending lists from index `0`, or store full worklist plus absolute cursor; add regression tests.

### 5. Event-level validation is mostly outside the single-tick model domain for sandwich samples

- Severity: high
- Location: `paper/mev_corrected.tex:1171`, `paper/mev_corrected.tex:1219`, `paper/mev_corrected.tex:1234`
- Status: confirmed
- Issue: Event-level formula validation leans on single-tick theory although 87.4% of classical sandwiches and almost all JIT-sandwiches are relevant multi-tick, and decoded slippage is unavailable.
- Why it matters: the strongest empirical conclusion is outside the stated model domain for much of the sandwich sample.
- Suggested fix: downgrade the validation language or add tick-aware replay/sensitivity before using it as formula support.

### 6. Reverse-backrun target is direction-insensitive and tolerance is loose

- Severity: medium
- Location: `scripts/mev_collect.py:779`, `paper/mev_corrected.tex:1137`
- Status: confirmed
- Issue: reverse-backrun `near_target` uses `r * P0` for both directions; the y->x symmetric target should be `P0 / r`. Also, the 1% tolerance is 20x the 0.05% pool fee.
- Why it matters: candidate labels and reverse-backrun diagnostics can admit or misclassify coincidental swaps.
- Suggested fix: make the target direction-aware and report threshold sensitivity.

### 7. Standalone slippage fetcher does not accept canonical `Swap` rows

- Severity: medium
- Location: `scripts/fetch_slippage_from_tx.py:543`, `scripts/data_fetch.py:1008`
- Status: confirmed
- Issue: standalone slippage fetching only accepts `eventType` values `swap_x2y`/`swap_y2x`, while canonical fetched data uses `Swap`.
- Why it matters: direct use on canonical CSVs can silently produce no hashes.
- Suggested fix: infer direction from `amount0/amount1`, or fail loudly when no eligible swaps are found.

### 8. Default Graph endpoint is stale

- Severity: medium
- Location: `scripts/data_fetch.py:70`
- Status: confirmed with current official docs
- Issue: default Graph endpoint is the deprecated hosted-service URL. The Graph says hosted service is no longer active as of June 12, 2024, and Uniswap documents gateway/API-key endpoints for v3.
- Why it matters: the first reproduction step can fail or depend on stale infrastructure.
- Suggested fix: require `UNIV3_GRAPH_URL` or default to a documented gateway pattern.

## Mathematical Checks

No active algebraic error was confirmed in the JIT, back-run, sandwich, or mixed self-funded formulas under their stated assumptions:

- fee-on-input
- single tick
- no gas/bribes/hedging
- no external slippage
- pre-strategy numeraire

The main math risks are scope and interpretation: regime transitions and bribe ceilings are calibrated gas-free numerical results, not general theorems.

## Code And Empirical Checks

Current `_5.csv` outputs are internally consistent with the newer Section 3 extension numbers spot-checked during review: correlations, gas coverage, and tick-class shares match the paper text.

The larger risks are upstream collection completeness, resume correctness, reverse-backrun labeling, and stale public report assets.

Tests exist, but they do not cover the highest-risk failure modes above.

## Cross-Document Consistency

Major mismatches found:

- README default window vs paper sample year
- docs summary table vs canonical `_5.csv`
- deep research report uses transient `turn...` citation handles
- empirical extensions plan reads as future work even though outputs are now reported
- notebook cells write/delete artifacts in canonical `mev_out`

## Open Questions

- Which TeX file is canonical for publication: `mev_corrected.tex` or `mev_revisioned.tex`?
- Which dataset is canonical for public docs: `_5.csv` current outputs or legacy unsuffixed outputs?
- Were current `mev_out` results generated through the timestamp + `id_gt` subgraph path?
- Should reverse back-runs remain in the main strategy comparison, or be reported only as noisy candidates?
