# Repository Guidelines

## Project Structure & Module Organization
- `scripts/`: runnable data-fetch, enrichment and MEV-detector scripts plus shared helpers.
- `data/`: local datasets + checkpoints (git-ignored; see `data/README.md`).
  - `data/raw/`, `data/interim/`, `data/processed/`, `data/checkpoints/`
- `mev_out/`: local generated results (CSVs/plots; git-ignored); preserve manuscript snapshots.
- `docs/`: historical rerun/provenance note; its retired-analysis commands are not a current workflow.
- `paper/`: LaTeX sources; build artifacts are ignored. Follow `paper/AGENTS.md` for paper-specific edits.

## Build, Test, and Development Commands
This repo is script-first (not a packaged library). Prefer the conda env `main`:

```bash
# current unit/regression suite
conda run -n main python -m pytest

# quick syntax/smoke check
conda run -n main python -m py_compile scripts/*.py scripts/mev_pipeline/*.py
```

Typical workflow:

```bash
conda run -n main python scripts/data_fetch.py
conda run -n main python scripts/mev_collect.py --in data/raw/univ3_<POOL>.csv --outdir mev_out/new_run --fee-bps 5
```

## Coding Style & Naming Conventions
Use explicit dataset and fresh output/checkpoint paths when reproducing results;
do not overwrite existing manuscript snapshots. See README for the current
pipeline and unresolved figure-generation/filter-provenance checks.

- Python: 4-space indentation, PEP8-ish, optimize for clarity/reproducibility.
- Add type hints for new/modified functions; add docstrings for “public” helpers (Summary/Parameters/Returns/Notes).
- Use `pathlib.Path` + repo-relative paths (avoid `/home/...` hard-coding).
- Avoid adding new dependencies unless necessary; document why in the PR.

## Testing Guidelines
- A pytest regression suite exists under `tests/`; run `conda run -n main python -m pytest` for broad logic changes or targeted test files for narrow fixes.
- `py_compile` and relevant `--help` runs are the minimum smoke checks for script-only or documentation-adjacent changes.
- If adding non-trivial logic, add or extend `pytest` tests under `tests/` with small fixture data (never commit multi-GB datasets).

## Commit & Pull Request Guidelines
- Git history is minimal (“Initial commit”, “Add files via upload”), so no strict convention exists.
- Recommended commit format: `scope: imperative summary` (e.g., `scripts: make outputs repo-relative`).
- PRs should include: goal + scientific intent, exact commands to reproduce, any new dependencies, and confirmation that `data/` and `mev_out/` are not committed.

## Security & Configuration Tips
- Do not commit RPC keys/secrets. Prefer environment variables (e.g., `MEV_RPC_URLS` for space-separated RPC endpoints) or local, untracked config.
