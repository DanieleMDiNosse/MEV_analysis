# Manuscript-centred removal candidates

## Scope and status

- Audited branch: `cleanup/leftovers`; baseline commit: `cd5652c78145ef503109985371d93dd4ae83c190`.
- Git working tree was clean at the start of the audit. The original candidate inventory below is preserved for traceability; execution status is recorded in the next section.
- Target deliverable: `paper/mev_review_humanized_corrected.tex`. Website and slides are treated as outside scope, not as scientifically invalid.
- Inventory: 111 tracked files; 65 primary removal candidates; 9 conditional candidates; 37 protected tracked files. These sets are disjoint and exhaustive for the audited tracked inventory.
- Confidence refers to relevance to the current manuscript, not proof that an artifact has no historical or independent research value.

## Cleanup execution

- Checkpoint committed BEFORE deletion: `0f2bd9eefbdd2238abda529748e564d486158466` (`chore: checkpoint before manuscript-centred cleanup`). All 65 selected files were verified byte-for-byte against that commit before removal.
- Completed: exactly the 65 tracked paths in section A were removed. Its original checkboxes are an audit inventory, not outstanding tasks. No paths from sections B, D or E were removed.
- All retained research code, manuscript source, bibliography and included figure PDFs are unchanged. Local `data/` and `mev_out/` file inventories, sizes and modification times are unchanged.
- README and root/paper AGENTS instructions were updated for the reduced repository. The retained historical rerun note is explicitly identified as historical, not a current executable workflow.
- Verification used a scratch copy of the reduced tree: 58 tests passed; Python compilation and data-fetch/collector `--help` checks passed using the `main` environment's Python 3.11 interpreter directly. The `conda run` wrapper failed activation and was not used to establish passing results.
- Full `latexmk` build passed. The final LaTeX log has no missing assets, unresolved citations/references or LaTeX errors; both retained figures were loaded. Layout warnings remain (3 overfull and 16 underfull boxes); the manuscript source was not changed.
- Static import/reference review and Git whitespace checks passed. Exact deletions were checked against section A; conditional paths and ignored scientific data remain protected.

To recover one deleted file without reverting the whole cleanup:

```bash
git restore --source=0f2bd9eefbdd2238abda529748e564d486158466 -- path/to/file
```

This recovers committed files only. Ignored datasets/outputs were not committed or deleted.

## What the manuscript actually uses

| Content | Source/dependency | Evidence |
|---|---|---|
| Attacker concentration rank plot | `paper/figures_st_app/top_attackers_rank_70pct.pdf` | TeX line 1174 |
| Gross-profit histograms | `paper/figures_st_app/profit_distribution_histograms.pdf` | TeX line 1196 |
| Market-volume charts and explanatory diagrams | TikZ/PGFPlots inside the manuscript | No external generator needed to compile these |
| Architecture comparison, PBS notation, glossary | Tables defined inside the manuscript | No imported CSV/TeX table files |
| Citations | `paper/bibliography.bib` | TeX line 1258 |
| Empirical counts, coverage and gross-profit claims | Pool event sample, `scripts/mev_collect.py`, canonical JIT/sandwich/back-run CSVs | TeX lines 1134–1206 |

Only two external graphics references were found; no `\input` or `\include` source dependencies were found. The absence of a graphic reference does not make the empirical detector or its input data disposable.

## Reproducibility issues that must survive cleanup

1. No current script or notebook was found that generates the two retained figure filenames or implements their histogram/rank plotting. The notebook generates older theoretical/back-run plots instead. Preserve both retained PDFs and the empirical CSVs; recover or implement their generators before claiming full figure reproducibility.
2. The manuscript describes a 1% reverse-back-run near-target window (lines 1146–1149). Current `scripts/mev_collect.py` retains a legacy 1% constant but defaults to a fee-scaled tolerance (lines 79–87). Establish the exact settings and data snapshot used for the manuscript before regenerating or replacing results.
3. `scripts/mev_pipeline/paths.py` selects processed event datasets ahead of raw/refetched files. Preserve current event files and use explicit input paths for reproduction; a refetch filename alone is not evidence that its data underlie the paper.
4. No root-level dependency/environment manifest was found. Preserve setup/reproduction notes until an accurate minimal replacement exists.

## A. Primary tracked removal candidates

These are outside the current manuscript dependency chain. Removal assumes the paper is the only maintained deliverable. Delete dependent deliverables and their exclusive tests together; update README/instructions rather than leaving references to deleted files.

### Unused manuscript figure assets (20 files)

High confidence: not referenced by the maintained TeX source. Some are still referenced by the old website/slides or produced by the extensions; remove those outside-scope consumers together.

- [ ] `paper/figures_st_app/blockbuilder_relay_validator.png`
- [ ] `paper/figures_st_app/dex_pipeline.pdf`
- [ ] `paper/figures_st_app/epsilon_max_jit_sand.pdf`
- [ ] `paper/figures_st_app/epsilon_max_sand.pdf`
- [ ] `paper/figures_st_app/jit_impact_x_paper.pdf`
- [ ] `paper/figures_st_app/jit_vs_non_jit_minted_liquidity_kde_sns.pdf`
- [ ] `paper/figures_st_app/obs_vs_pred_backrun_by_direction.pdf`
- [ ] `paper/figures_st_app/profits_comparison.pdf`
- [ ] `paper/figures_st_app/regime_transition_subplots.pdf`
- [ ] `paper/figures_st_app/sand_impact_x_paper.pdf`
- [ ] `paper/figures_st_app/sandwich_profit_vs_epsilon.pdf`
- [ ] `paper/figures_st_app/sandwiched_swaps_amounts_comparison.pdf`
- [ ] `paper/figures_st_app/section3_ext_alpha_distribution.pdf`
- [ ] `paper/figures_st_app/section3_ext_complete_parameter_comparison.pdf`
- [ ] `paper/figures_st_app/section3_ext_complete_parameter_net_profit.pdf`
- [ ] `paper/figures_st_app/section3_ext_gas_net_profit.pdf`
- [ ] `paper/figures_st_app/section3_ext_residuals_by_sigma.pdf`
- [ ] `paper/figures_st_app/section3_ext_slippage_coverage.pdf`
- [ ] `paper/figures_st_app/section3_ext_theory_vs_realized.pdf`
- [ ] `paper/figures_st_app/section3_ext_tick_crossing_diagnostics.pdf`

### Superseded empirical/theory analysis scripts (11 files)

High confidence for manuscript scope: produce profit-versus-size, alpha, slippage, gas/net-profit, tick-crossing and theoretical-comparison analyses not present in the current paper. They are not the missing rank/histogram generators.

- [ ] `scripts/sand_jit_fr_vs_br.py`
- [ ] `scripts/section3_alpha_distribution.py`
- [ ] `scripts/section3_complete_parameter_net_profit.py`
- [ ] `scripts/section3_complete_parameter_profit_comparison.py`
- [ ] `scripts/section3_empirical.py`
- [ ] `scripts/section3_empirical_simple.py`
- [ ] `scripts/section3_event_level_theory_vs_realized.py`
- [ ] `scripts/section3_extension_figures.py`
- [ ] `scripts/section3_net_profit_after_gas.py`
- [ ] `scripts/section3_slippage_coverage.py`
- [ ] `scripts/section3_tick_crossing_diagnostics.py`

### Exploratory notebook and its standalone export (2 files)

High confidence for current manuscript: inspected code cells generate theoretical landscapes, animations and back-run comparisons, not the retained two figures.

- [ ] `notebooks/mev_profit_analysis.ipynb`
- [ ] `notebooks/recalculated_derivative_plot.png`

### Website/report deliverable (remove as a unit) (19 files)

High confidence for manuscript scope: GitHub Pages report, duplicate exports, older compiled PDF, planning/research notes and its table builder are not manuscript inputs. This intentionally retires the website.

- [ ] `docs/assets/figures/abs_vs_pred_backrun.pdf`
- [ ] `docs/assets/figures/epsilon_max_jit_sand.pdf`
- [ ] `docs/assets/figures/epsilon_max_sand.pdf`
- [ ] `docs/assets/figures/obs_vs_pred_backrun.pdf`
- [ ] `docs/assets/figures/profits_comparison.pdf`
- [ ] `docs/assets/figures/regime_transition_subplots.pdf`
- [ ] `docs/assets/figures/section3_profit_vs_sigma.png`
- [ ] `docs/assets/figures/section3_scatter_by_strategy.png`
- [ ] `docs/assets/html/section3_scatter_by_strategy_30.0.html`
- [ ] `docs/assets/paper/mev_corrected.pdf`
- [ ] `docs/assets/tables/summary_metrics.csv`
- [ ] `docs/assets/tables/summary_metrics.md`
- [ ] `docs/assets/tables/top_origins.csv`
- [ ] `docs/deep-research-report.md`
- [ ] `docs/index.md`
- [ ] `docs/reverse_backrun_detection_approaches.md`
- [ ] `docs/scripts/build_report_assets.py`
- [ ] `docs/section3_empirical_extensions_plan.md`
- [ ] `docs/subagents.sh`

### Slide deliverable (remove as a unit) (8 files)

High confidence for manuscript scope: presentation-only deck and PNG assets. This intentionally retires the slides.

- [ ] `slides/assets/figures/empirical_profits.png`
- [ ] `slides/assets/figures/epsilon_max_jit_sand.png`
- [ ] `slides/assets/figures/epsilon_max_sand.png`
- [ ] `slides/assets/figures/obs_vs_pred_backrun.png`
- [ ] `slides/assets/figures/pbs.png`
- [ ] `slides/assets/figures/profits_comparison.png`
- [ ] `slides/assets/figures/regime_transition_subplots.png`
- [ ] `slides/deck.md`

### Tests exclusively for removed report/extension code (5 files)

High confidence only when their corresponding modules are removed. Keep all detector/fetching/shared-library regression tests.

- [ ] `tests/test_report_assets.py`
- [ ] `tests/test_section3_complete_parameter_net_profit.py`
- [ ] `tests/test_section3_complete_parameter_profit_comparison.py`
- [ ] `tests/test_section3_event_level_theory_vs_realized.py`
- [ ] `tests/test_section3_slippage_coverage.py`

## B. Conditional tracked candidates

| Path | Condition before removal |
|---|---|
| `scripts/add_gas.py` | Paper reports gross rather than gas-net profits. Remove only after confirming it is not needed to reconstruct the chosen input snapshot. |
| `scripts/fetch_slippage_from_tx.py` | Current manuscript reports no calldata-slippage analysis; remove with the slippage extension after confirming no missing figure-generation workflow uses it. |
| `tests/test_fetch_slippage_from_tx.py` | Remove only together with the slippage fetcher. |
| `docs/rerun_analysis_after_fixes.md` | First migrate essential sample-window, explicit-input, detector-flag and validation instructions to README; preserve the provenance warnings. |
| `paper/Ultimissimi commenti.docx` | Author/reviewer feedback, not a build input. Remove only if the comments are resolved or safely archived. |
| `paper/plan.md` | Editorial planning, not a build input. Confirm no unresolved obligations before removal. |
| `.codex/agents/redteam-reviewer.toml` | Optional review tooling; remove only if no longer wanted. Not required for paper compilation. |
| `paper/.codex/agents/meaning-guard.toml` | Optional manuscript review tooling; remove only if no longer wanted. |
| `paper/.codex/config.toml` | Optional manuscript tooling configuration; remove with its associated tooling if unwanted. |

## C. Protected tracked files

Keep manuscript sources, its two figures, the fetch/detector dependency closure, origin enrichment, shared helpers, regression tests, legal metadata and data-layout documentation. Shared plotting/RPC helpers are kept conservatively because retained tests or optional enrichment still use them; unused library internals can be considered in a later narrowly scoped change.

- `.gitignore`
- `AGENTS.md`
- `LICENSE`
- `README.md`
- `data/README.md`
- `data/checkpoints/.gitkeep`
- `data/interim/.gitkeep`
- `data/processed/.gitkeep`
- `data/raw/.gitkeep`
- `mev_out/README.md`
- `paper/AGENTS.md`
- `paper/bibliography.bib`
- `paper/figures_st_app/profit_distribution_histograms.pdf`
- `paper/figures_st_app/top_attackers_rank_70pct.pdf`
- `paper/mev_review_humanized_corrected.tex`
- `scripts/add_origin.py`
- `scripts/data_fetch.py`
- `scripts/mev_collect.py`
- `scripts/mev_pipeline/__init__.py`
- `scripts/mev_pipeline/paths.py`
- `scripts/mev_pipeline/plotting.py`
- `scripts/mev_pipeline/rpc.py`
- `scripts/mev_pipeline/theory.py`
- `scripts/mev_pipeline/validation.py`
- `scripts/quarantined_rpc.py`
- `scripts/univ3_amounts.py`
- `scripts/univ3_checkpoint.py`
- `scripts/univ3_rpc_swap_liquidity.py`
- `scripts/univ3_subgraph_client.py`
- `tests/conftest.py`
- `tests/test_adaptive_rpc_workload.py`
- `tests/test_data_fetch_rpc_preflight.py`
- `tests/test_enrichment_resume.py`
- `tests/test_mev_collect_detectors.py`
- `tests/test_pipeline_shared.py`
- `tests/test_univ3_subgraph_client_retries.py`
- `tests/test_univ3_subgraph_pagination.py`

`tests/test_enrichment_resume.py` covers both origin and gas enrichment: do not delete the whole test file if dropping gas enrichment. Adapt only the gas-specific tests. `tests/test_pipeline_shared.py` still exercises `mev_pipeline.plotting`; retain the helper or deliberately adapt that test before pruning it.

## D. Ignored local plot/export candidates

The following 94 existing local files are plots/animations/interactive exports outside the current manuscript. They are ignored by Git. A checkpoint commit DOES NOT back them up: archive any outputs worth retaining before deleting them. This is a list, not deletion authorization.

- [ ] `mev_out/abs_vs_pred_backrun.pdf`
- [ ] `mev_out/animation_frames/frame_000.png`
- [ ] `mev_out/animation_frames/frame_001.png`
- [ ] `mev_out/animation_frames/frame_002.png`
- [ ] `mev_out/animation_frames/frame_003.png`
- [ ] `mev_out/animation_frames/frame_004.png`
- [ ] `mev_out/animation_frames/frame_005.png`
- [ ] `mev_out/animation_frames/frame_006.png`
- [ ] `mev_out/animation_frames/frame_007.png`
- [ ] `mev_out/animation_frames/frame_008.png`
- [ ] `mev_out/animation_frames/frame_009.png`
- [ ] `mev_out/animation_frames/frame_010.png`
- [ ] `mev_out/animation_frames/frame_011.png`
- [ ] `mev_out/animation_frames/frame_012.png`
- [ ] `mev_out/animation_frames/frame_013.png`
- [ ] `mev_out/animation_frames/frame_014.png`
- [ ] `mev_out/animation_frames/frame_015.png`
- [ ] `mev_out/animation_frames/frame_016.png`
- [ ] `mev_out/animation_frames/frame_017.png`
- [ ] `mev_out/animation_frames/frame_018.png`
- [ ] `mev_out/animation_frames/frame_019.png`
- [ ] `mev_out/animation_frames/frame_020.png`
- [ ] `mev_out/animation_frames/frame_021.png`
- [ ] `mev_out/animation_frames/frame_022.png`
- [ ] `mev_out/animation_frames/frame_023.png`
- [ ] `mev_out/animation_frames/frame_024.png`
- [ ] `mev_out/animation_frames/frame_025.png`
- [ ] `mev_out/animation_frames/frame_026.png`
- [ ] `mev_out/animation_frames/frame_027.png`
- [ ] `mev_out/animation_frames/frame_028.png`
- [ ] `mev_out/animation_frames/frame_029.png`
- [ ] `mev_out/animation_frames/frame_030.png`
- [ ] `mev_out/animation_frames/frame_031.png`
- [ ] `mev_out/animation_frames/frame_032.png`
- [ ] `mev_out/animation_frames/frame_033.png`
- [ ] `mev_out/animation_frames/frame_034.png`
- [ ] `mev_out/animation_frames/frame_035.png`
- [ ] `mev_out/animation_frames/frame_036.png`
- [ ] `mev_out/animation_frames/frame_037.png`
- [ ] `mev_out/animation_frames/frame_038.png`
- [ ] `mev_out/animation_frames/frame_039.png`
- [ ] `mev_out/epsilon_max_jit_sand.pdf`
- [ ] `mev_out/epsilon_max_sand.pdf`
- [ ] `mev_out/jit_sandwich_profit_3d_colorized_0.003.gif`
- [ ] `mev_out/obs_vs_pred_backrun.pdf`
- [ ] `mev_out/obs_vs_pred_backrun_by_dir.pdf`
- [ ] `mev_out/obs_vs_pred_backrun_by_direction.pdf`
- [ ] `mev_out/profit_landscape_animation.gif`
- [ ] `mev_out/profits.pdf`
- [ ] `mev_out/profits_0.0005.pdf`
- [ ] `mev_out/profits_0.003.pdf`
- [ ] `mev_out/profits_comparison.pdf`
- [ ] `mev_out/profits_comparison_0.0001.pdf`
- [ ] `mev_out/profits_comparison_0.0005.pdf`
- [ ] `mev_out/profits_comparison_0.003.pdf`
- [ ] `mev_out/profits_zoom.pdf`
- [ ] `mev_out/recalculated_derivative_plot.png`
- [ ] `mev_out/regime_transition.pdf`
- [ ] `mev_out/regime_transition_0.0001.pdf`
- [ ] `mev_out/regime_transition_0.0005.pdf`
- [ ] `mev_out/regime_transition_0.003.pdf`
- [ ] `mev_out/regime_transition_subplots.pdf`
- [ ] `mev_out/section3_extension_figures/html/section3_ext_alpha_distribution.html`
- [ ] `mev_out/section3_extension_figures/html/section3_ext_complete_parameter_comparison.html`
- [ ] `mev_out/section3_extension_figures/html/section3_ext_complete_parameter_net_profit.html`
- [ ] `mev_out/section3_extension_figures/html/section3_ext_gas_net_profit.html`
- [ ] `mev_out/section3_extension_figures/html/section3_ext_residuals_by_sigma.html`
- [ ] `mev_out/section3_extension_figures/html/section3_ext_slippage_coverage.html`
- [ ] `mev_out/section3_extension_figures/html/section3_ext_theory_vs_realized.html`
- [ ] `mev_out/section3_extension_figures/html/section3_ext_tick_crossing_diagnostics.html`
- [ ] `mev_out/section3_extension_figures/pdf/section3_ext_alpha_distribution.pdf`
- [ ] `mev_out/section3_extension_figures/pdf/section3_ext_complete_parameter_comparison.pdf`
- [ ] `mev_out/section3_extension_figures/pdf/section3_ext_complete_parameter_net_profit.pdf`
- [ ] `mev_out/section3_extension_figures/pdf/section3_ext_gas_net_profit.pdf`
- [ ] `mev_out/section3_extension_figures/pdf/section3_ext_residuals_by_sigma.pdf`
- [ ] `mev_out/section3_extension_figures/pdf/section3_ext_slippage_coverage.pdf`
- [ ] `mev_out/section3_extension_figures/pdf/section3_ext_theory_vs_realized.pdf`
- [ ] `mev_out/section3_extension_figures/pdf/section3_ext_tick_crossing_diagnostics.pdf`
- [ ] `mev_out/section3_extension_figures/png/section3_ext_alpha_distribution.png`
- [ ] `mev_out/section3_extension_figures/png/section3_ext_complete_parameter_comparison.png`
- [ ] `mev_out/section3_extension_figures/png/section3_ext_complete_parameter_net_profit.png`
- [ ] `mev_out/section3_extension_figures/png/section3_ext_gas_net_profit.png`
- [ ] `mev_out/section3_extension_figures/png/section3_ext_residuals_by_sigma.png`
- [ ] `mev_out/section3_extension_figures/png/section3_ext_slippage_coverage.png`
- [ ] `mev_out/section3_extension_figures/png/section3_ext_theory_vs_realized.png`
- [ ] `mev_out/section3_extension_figures/png/section3_ext_tick_crossing_diagnostics.png`
- [ ] `mev_out/section3_profit_vs_sigma.html`
- [ ] `mev_out/section3_profit_vs_sigma.pdf`
- [ ] `mev_out/section3_profit_vs_sigma.png`
- [ ] `mev_out/section3_profit_vs_sigma_strategy_theory.html`
- [ ] `mev_out/section3_profit_vs_sigma_strategy_theory.pdf`
- [ ] `mev_out/section3_scatter_by_strategy.html`
- [ ] `mev_out/section3_scatter_by_strategy.png`
- [ ] `mev_out/section3_scatter_by_strategy_30.0.html`

## E. Local scientific data and provenance: review, do not delete yet

The following files are not included in the removal set. Preserve canonical tidy CSVs and their exact input snapshot. Other outputs, legacy fee variants, checkpoints, caches, backups and extension metadata require provenance/retention review; filenames do not establish redundancy. All are ignored by Git and need a separate backup if removal is later approved.

- `data/checkpoints/univ3_checkpoint.json`
- `data/checkpoints/univ3_checkpoint.json.bak_20260301T172123Z`
- `data/checkpoints/univ3_checkpoint.json.bak_20260301T182546Z`
- `data/checkpoints/univ3_usdc_weth_05_2023_refetch.json`
- `data/interim/section3_victim_swap_hashes.csv`
- `data/processed/univ3_pool_events_with_origin.csv`
- `data/processed/univ3_pool_events_with_running_state.csv`
- `data/raw/univ3_0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640.csv.bak_20260301T160518Z`
- `data/raw/univ3_0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640.csv.bak_20260301T163808Z`
- `data/raw/univ3_0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640.csv.bak_20260301T182546Z`
- `data/raw/univ3_0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640_fullgas.csv`
- `data/raw/univ3_0xe0554a476a092703abdb3ef35c80e0d76d32939f.csv`
- `data/raw/univ3_usdc_weth_05_2023_refetch.csv`
- `data/raw/usdc_weth_05.csv`
- `mev_out/cache/section3_complete_parameter_net_profit_pre_strict_reverse_cache.csv`
- `mev_out/cache/section3_complete_parameter_profit_comparison_pre_strict_reverse_cache.csv`
- `mev_out/jit_cycles_tidy.csv`
- `mev_out/jit_cycles_tidy_0.0005.csv`
- `mev_out/jit_cycles_tidy_5.csv`
- `mev_out/jit_cycles_tidy_None.csv`
- `mev_out/reverse_backruns_tidy.csv`
- `mev_out/reverse_backruns_tidy_0.0005.csv`
- `mev_out/reverse_backruns_tidy_5.csv`
- `mev_out/reverse_backruns_tidy_None.csv`
- `mev_out/sandwich_attacks_tidy.csv`
- `mev_out/sandwich_attacks_tidy_0.0005.csv`
- `mev_out/sandwich_attacks_tidy_5.csv`
- `mev_out/sandwich_attacks_tidy_None.csv`
- `mev_out/sandwich_attacks_tidy_self_funded_0.0005.csv`
- `mev_out/sandwich_attacks_tidy_self_funded_5.csv`
- `mev_out/sandwich_attacks_tidy_self_funded_None.csv`
- `mev_out/section3_alpha_distribution.csv`
- `mev_out/section3_complete_parameter_net_profit.csv`
- `mev_out/section3_complete_parameter_net_profit_summary.csv`
- `mev_out/section3_complete_parameter_profit_comparison.csv`
- `mev_out/section3_complete_parameter_profit_summary.csv`
- `mev_out/section3_event_level_theory_vs_realized.csv`
- `mev_out/section3_extension_figures/meta.json`
- `mev_out/section3_extension_figures/tables/alpha_quantiles_by_strategy.csv`
- `mev_out/section3_extension_figures/tables/gas_summary_by_strategy.csv`
- `mev_out/section3_extension_figures/tables/tick_crossing_summary_by_strategy.csv`
- `mev_out/section3_net_profit_after_gas.csv`
- `mev_out/section3_slippage_coverage_summary.csv`
- `mev_out/section3_slippage_event_level.csv`
- `mev_out/section3_tick_crossing_diagnostics.csv`

In particular, protect `mev_out/jit_cycles_tidy_5.csv`, `mev_out/sandwich_attacks_tidy_5.csv` and `mev_out/reverse_backruns_tidy_5.csv`, plus raw/processed events until the manuscript snapshot is identified. Do not treat `data/raw/*.bak_*` as disposable raw data. Retain `mev_out/section3_extension_figures/meta.json` with its referenced inputs/outputs if preserving extension provenance.

Python bytecode and pytest caches are regenerable housekeeping candidates, but are not individually enumerated here and are not research-output removal targets. Never use broad `git clean` or recursive directory deletion for this plan.

## F. Mandatory pre-removal checkpoint and validation

1. Review and approve exact paths from sections A/B/D. Re-check Git status and protect any new user changes.
2. Before deleting ANY tracked file, create a checkpoint commit including this plan and all approved tracked work. Stage explicit paths, not a blanket add; inspect the staged diff and verify the commit exists. The audited baseline commit is recorded above but does not back up future work.
3. Separately archive approved ignored outputs and scientific data. Git commits do not preserve these. Record archive location and checksums; do not force-add secrets or multi-GB datasets.
4. Migrate essential reproduction instructions out of removable docs and update README/AGENTS references to the retired report, notebook, slides and analyses. Preserve license and repository instructions; correct the stale TeX entrypoint in `paper/AGENTS.md` if editing it.
5. Delete only approved enumerated paths. Do not remove scientific data as part of directory-wide pruning.
6. In a scratch copy of the proposed reduced tree, verify the remaining Python import closure, run retained tests in the project environment, and compile the maintained manuscript with `latexmk -pdf -interaction=nonstopmode -halt-on-error mev_review_humanized_corrected.tex` from `paper/`. Inspect logs for missing figures/citations/references.
7. Confirm both retained figures resolve and the empirical claims retain traceable data/settings. Missing figure generators and the tolerance discrepancy above remain explicit blockers to claiming full analysis reproduction.
8. Inspect final Git diff/status and compare exact deletions against the approved list. Commit cleanup separately if requested.

## Audit performed for this document

- Inspected tracked inventory, clean Git status, current TeX source, data/output conventions, script inputs/outputs, local imports, notebook code cells, and repository-wide references to the retained figures.
- Checked the proposed tracked partition and remaining static local imports programmatically.
- No scripts, research inputs or generated figures were modified; no analysis rerun or LaTeX build was needed/performed for this list-only task.
