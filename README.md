[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202) [![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/panglongdu/nonogram-entry/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202) [![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/panglongdu/nonogram-entry/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram solver — make.fun bounty nonogram-solver-01-run-20261202

A single-file Node 22 solver (`main.ts`, no dependencies) for the make.fun
nonogram bounty: exact line solving by dynamic programming, propagation to a
fixed point, full cell probing, line probing, and deterministic depth-first
search that branches on the most constrained line's placements. All work is
counted in line solves, never the wall clock, so two runs write the same
bytes.

Practice set: 600,000 of 1,000,000 (the six smaller instances solved; the
60–70 ones are usually out of reach in the 60-second wall). Four fresh sets
drawn with the kit's own generator scored 400,000–700,000 (typically
600,000). House baseline line-guess 1.0.0 scores 200,000 on the practice
set.
