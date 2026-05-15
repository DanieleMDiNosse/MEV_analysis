---
name: paper-clarity-pass
description: Audit, revise, and verify a LaTeX paper passage for clarity while preserving scientific meaning.
---

Use this skill when working on scientific prose inside `paper/`, especially LaTeX sections of the manuscript.

## Purpose
Improve clarity, readability, and local flow without changing technical meaning.

## Default workflow

### Step 1: Audit
Before rewriting, identify the main readability problems.

For the given passage:
- identify the hardest parts to follow,
- explain why they are hard to follow,
- classify each issue as one or more of:
  - sentence complexity,
  - excessive jargon,
  - logical jump,
  - overloaded paragraph,
  - weak topic sentence,
  - ambiguous referent,
  - missing transition,
  - undefined term,
  - poor information order.

### Step 2: Conservative revision
Rewrite only what is needed.

Rules:
- preserve scientific meaning,
- preserve LaTeX syntax,
- preserve citations, labels, references, equations, and notation,
- prefer local edits,
- avoid changing paragraph structure unless necessary for clarity.
- add examples if the concept is difficult but important.

### Step 3: Semantic verification
Compare the revised passage to the original.

Check for:
- changed claims,
- changed assumptions,
- stronger or weaker conclusions,
- altered causal interpretation,
- altered mathematical meaning,
- omitted caveats.

If any risk exists, flag it explicitly.

## Default output format

## Diagnosis
- issue 1
- issue 2
- issue 3

## Revised text
[full revised passage]

## Semantic risk
Choose one:
- none
- low
- medium

Explain briefly.

## Notes
- terminology preserved?
- transitions improved?
- sentence complexity reduced?

## When the user asks for patch-style help
If the user wants file edits, produce a minimal patch or apply the edit directly, preserving formatting and compilation safety.

## When NOT to use broad rewrites
Do not rewrite an entire section at once unless explicitly requested.
Prefer:
- 1 paragraph at a time,
- or 1 short subsection at a time.

## Special care for this repository
The manuscript concerns technically dense material. Do not oversimplify MEV, AMM, DeFi, or market microstructure concepts. Prefer clarity through structure, not through loss of precision.
