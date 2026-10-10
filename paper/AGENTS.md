# Paper-specific instructions

This directory contains the scientific paper source and compiled artifacts.

## Scope
These instructions apply to work inside `paper/` only.

## Primary goal
Improve the paper's clarity, readability, and argumentative flow while preserving scientific correctness and technical precision.

## Hard constraints
- Do not change the scientific meaning unless explicitly asked.
- Do not weaken, strengthen, or reinterpret claims silently.
- Do not remove important assumptions, caveats, or limitations.
- Preserve notation, symbols, equations, theorem statements, definitions, and mathematical meaning.
- Preserve LaTeX structure and compilation integrity.
- Preserve `\cite{}`, `\ref{}`, `\eqref{}`, `\label{}`, `\footnote{}`, environments, macros, and comments unless explicitly asked to modify them.
- Do not modify bibliography entries in `bibliography.bib` unless explicitly asked.
- Do not rename files or labels unless strictly necessary.
- Prefer minimal local edits over broad rewrites.

## Editorial policy
When revising prose:
1. Diagnose readability problems first.
2. Then revise conservatively.
3. Then verify semantic fidelity against the original text.
4. Flag any sentence where simplification may have shifted meaning.

## Style targets
Write for a scientifically literate reader who is not necessarily a specialist in MEV, AMMs, or market microstructure.

Prefer:
- shorter sentences,
- explicit topic sentences,
- smoother transitions,
- fewer stacked subordinate clauses,
- fewer ambiguous pronouns,
- less unnecessary jargon when a precise simpler phrase exists,
- example for clarity for the hardest concepts.

Avoid:
- informal tone,
- vague replacements for technical terms,
- unnecessary rhetorical flourishes,
- overcompression of key arguments.

## Granularity
Default to editing:
- one paragraph at a time, or
- one short subsection at a time.

Avoid full-paper rewrites unless explicitly requested.

## Safe workflow
For nontrivial edits, use this sequence:
1. Audit the passage and identify why it is hard to follow.
2. Revise the passage conservatively.
3. Compare original vs revised text for semantic drift.
4. Only then apply or propose the patch.

## Build / validation
After modifying LaTeX source, prefer checking that the document still builds.

If needed, use a conservative compile command such as:
- `latexmk -pdf -interaction=nonstopmode -halt-on-error mev_review_humanized_corrected.tex` (from `paper/`)

If build artifacts change, do not treat them as source edits.

## File awareness
Important paper files include:
- `mev_review_humanized_corrected.tex`
- `bibliography.bib`
- figures under `figures_st_app/`

Do not modify generated files such as:
- `.aux`
- `.bbl`
- `.blg`
- `.fdb_latexmk`
- `.fls`
- `.log`
- `.synctex.gz`

unless the user explicitly asks.

## Output expectations
When asked to revise text, prefer this output structure:
- Diagnosis
- Revised text
- Semantic risk
- Notes

When asked to patch files, provide the exact patch or make the edit directly if requested.
