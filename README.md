# Gridlock Solver

A nonogram solver for the make.fun bounty
[Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202).

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Prize pool](https://img.shields.io/badge/prize%20pool-%24150-green)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Places](https://img.shields.io/badge/places-50-orange)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

## What it does

One run answers all 10 instances (`i001`–`i010`) of a set. Each instance is a
nonogram: `puzzle.txt` holds the width and height, then the block lengths of
every row and every column. The solver writes `solution.txt` for each instance
— one line per row of `#` (filled) and `.` (empty).

## How it works

- **Line solver** — forward/backward dynamic programming over clue blocks:
  for a line with some known cells it finds every cell that is the same in
  all consistent placements, and counts the placements.
- **Propagation** — rows and columns are solved to a fixpoint with a work
  queue; a child search node only re-solves the lines the new placement
  touched, so wrong branches die cheaply.
- **Belief propagation** — loopy message passing between the row and column
  factors (log-space weighted line DPs, damped updates). On the large dense
  puzzles plain line propagation determines almost nothing, but the
  marginals sharpen until most cells are near-certain; decimation then fixes
  the confident cells and propagation finishes the rest.
- **Line probing and search** — for the most constrained line, every placement
  is tried and propagated, keeping what all survivors agree on; when that
  stalls, the search branches on the line with the fewest placements, ordered
  by how well each placement agrees with the perpendicular lines' placement
  counts.
- **Deterministic** — work is budgeted by iterations and search nodes only,
  never by the clock, so two runs write byte-identical output. If a budget
  runs out, an instance is still answered with a format-valid grid.

## Run it

```sh
node main.ts [inputDir] [outputDir]
```

Defaults are `/input` and `/output` (the grader's layout). No dependencies,
no network. Node 22.

## Practice result

| | |
|---|---|
| Practice score | **1,000,000 / 1,000,000** (all 10 instances solved) |
| Run 1 | 16.0 s |
| Run 2 | 16.2 s, byte-identical output |
| Wall budget | 60 s |

## Referral

Trying make.fun bounties yourself? Use my referral link:
https://make.fun/r/ka6h1nvp
