# Nonogram Solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![make.fun · nonogram-solver-01-run-20261202 · rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Khamami13/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![make.fun · nonogram-solver-01-run-20261202 · reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Khamami13/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

An exact, deterministic nonogram solver in a single `main.ts` (Node 22,
no dependencies), built for the make.fun bounty
`nonogram-solver-01-run-20261202`.

## How it works

1. **Exact line solving.** Every row and column is solved with a
   forward/backward dynamic program over its block clues: a cell is forced
   filled (or empty) when it takes that value in *every* placement
   consistent with the cells already known. A capped DP count of each
   line's completions is kept alongside.
2. **Propagation to a fixed point.** Lines are re-solved only when a
   crossing line changed one of their cells (dirty queue), until nothing
   changes any more.
3. **Belief-propagation decimation.** When propagation stalls (the big
   puzzles leave ~2,000 cells unknown), the solver runs loopy belief
   propagation (sum-product, damped) over the grid, pins the cells it is
   very sure about (belief ≥ 0.99 / ≤ 0.01), re-propagates exactly, and
   repeats. A threshold ladder (0.99 → 0.999 → 0.9999 → 0.99999) falls
   back to stricter pins when a batch contradicts the clues, so a wrong
   confident cell can never poison the search.
4. **Backtracking search.** If cells are still unknown, the solver branches
   on the undecided line with the fewest completions: whole-line placements
   when there are few (≤ 32), ordered by their BP log-likelihood, otherwise
   the single cell where BP is most confident, BP's preferred value first.
   A row-constructor fallback (best-first row placements, BP-guided) runs
   if the DFS exhausts its node budget.
5. **Deterministic by construction.** Fixed iteration order, no clock, no
   randomness, no environment reads. The search is budgeted by node count,
   never by wall time, so two runs produce byte-identical output.

## Run it

```sh
node main.ts            # reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
```

For local testing, point it at a directory with the same layout:

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`solution.txt` holds one line per row of `#` / `.`, exactly the puzzle's
width per line.

## License

MIT — see `LICENSE`.
