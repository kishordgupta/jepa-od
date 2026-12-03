# Plan of the revision's tests (family R)

Written on 2026-12-03, after the runs of `benchmarks/run_tsb_wm.sh` were started and before any of their measures
was read. Kept locally with the paper (not committed to the public repository), so the paper calls the family
"fixed before its results were read" but not pre-registered.

Data: all 200 multivariate and all 870 univariate series of TSB-AD (all five lists pooled per set), seed 42, VUS-PR,
score `pred` (the surprise) unless named otherwise. Each test is a two-sided Wilcoxon signed-rank test paired by
series; Holm's correction over the whole family of 38 tests; "ahead" / "behind" means significant after the
correction. Every test is also reported with the two-stage (source, then series) bootstrap interval of the mean
difference of `paper/source_stats.py`, which is the robustness check and not a second decision rule.

| # | comparison (a vs b) | recipes | sets | tests |
|---|---|---|---|---|
| 1 | trained vs zero epochs | lejepa, lewm | M, U | 4 |
| 2 | trained vs frozen random encoder (trained predictor) | lejepa, lewm | M, U | 4 |
| 3 | frozen random encoder vs zero epochs | lejepa, lewm | M, U | 4 |
| 4 | trained in true order vs trained on shuffled order | lejepa, lewm | M, U | 4 |
| 5 | latent target vs observation target | lejepa, lewm | M, U | 4 |
| 6 | next-state mask (forecast) vs block mask, same network | lejepa | M, U | 2 |
| 7 | next-state mask trained vs zero epochs | lejepa | M, U | 2 |
| 8 | open-loop rollout (mean of horizons) vs teacher forcing on the same patches | lewm | M, U | 2 |
| 9 | 100 epochs vs 10 epochs | lejepa, lewm | M, U | 4 |
| 10 | large network (d=256, 4 layers, 20,000 windows) vs default, both 10 epochs | lejepa, lewm | M, U | 4 |
| 11 | large network trained (10 epochs) vs zero epochs | lejepa, lewm | M, U | 4 |
|  | total |  |  | 38 |

Readings fixed in advance:
- The surprise is *learned* in a cell when 1 is ahead.
- The *dynamics* are learned when 4 is ahead (the true order matters for the surprise).
- *Representation learning* matters when 2 is ahead; a *trained predictor on random features* suffices when 2 is
  not separated and 3 is ahead.
- *Latent* prediction helps when 5 is ahead; observation-space prediction is as good when 5 is not separated.
- More *budget* or *scale* makes the surprise more learned when 9 or 10 is ahead and 11 is ahead.
Everything else in the revision (per-horizon scores, per-source tables, the 1-, 3- and 30-epoch points, the window
and embedding scores of the controls) is descriptive.

## Addendum, 2026-12-03 (written after family R was read, before any run below started)

Family R showed that 100 epochs make the masked surprise more learned (R9 ahead on M and U, +0.095 on U). Whether
that extra part comes from the order of time or from a learned representation is not tested by family R. A second,
separate family (R+) asks it with the two controls of R2 and R4 trained for 100 epochs, masked recipe only:

| # | comparison (a vs b) | recipes | sets | tests |
|---|---|---|---|---|
| 12 | 100 epochs, true order vs 100 epochs, shuffled order | lejepa | M, U | 2 |
| 13 | 100 epochs vs 100 epochs with a frozen random encoder | lejepa | M, U | 2 |
|  | total |  |  | 4 |

Holm over these 4 tests. Readings fixed in advance: the extra learning of long training is *dynamics* when 12 is
ahead and the gap of 12 at 100 epochs is larger than that of R4 at 10 epochs; it needs *representation learning*
when 13 is ahead. Any other reading of these runs is descriptive.
