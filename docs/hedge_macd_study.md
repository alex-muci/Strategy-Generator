# AdaHedge over multi-horizon trend experts (MACD and friends)

Question: would the hedge learner work on the real series in `data_dump/` if
its experts were short, medium and long-term trend indicators (MACD-style
EWMAC, time-series momentum, moving-average crosses) rather than the channel-
break ladders?

Reproduce with `python extra_utils/hedge_study/macd_experts.py` (about four
minutes; `--quick` skips the planted series). The learner is the repo's own
(`strategy._stance_loss`, `strategy._adahedge_loop`), so this tests the
expert set, not a new algorithm.

## Setup

- **12 experts, 2 to 256 bars.**
  - EWMAC 2/8, 4/16, 8/32, 16/64, 32/128 and 64/256. Each is the gap between
    two EMAs over the std of 60 close differences, scaled with Carver's
    forecast scalars and capped at ±1.
  - TSMOM 21, 63, 126 and 252: the sign of the n-bar change.
  - SMA crosses 20/100 and 50/200: the sign of the gap.
  - Three groups of four experts each, equal-weighted inside: short (2-32
    bars and TSMOM 21), medium (16-128, TSMOM 63, MA 20/100) and long
    (64-256, TSMOM 126 and 252, MA 50/200).
- **One P&L rule for every strategy.**
  - The position set at the close fills at the next open and is held to the
    open after.
  - Positions are vol-targeted to 15 % a year, with costs of 5 bp a side.
  - Scoring runs from bar 900 (August 2019), once every expert is formed.
- **Benchmarks.**
  - Equal weight of the same 12 experts. This is the benchmark that matters:
    the learner adds value only if it beats it.
  - Each expert on its own.
  - Buy and hold.

## Result: equal weight wins; the hedge never beats it

Out-of-sample Sharpe from August 2019:

| | SPY | TLT | GLD | USO | avg |
|---|---|---|---|---|---|
| buy and hold | 0.83 | -0.24 | 1.09 | 0.37 | 0.51 |
| **equal weight, 12 experts** | 0.47 | 0.07 | 0.66 | 0.02 | **0.30** |
| short group | -0.15 | -0.18 | 0.14 | 0.11 | -0.02 |
| medium group | 0.45 | 0.18 | 0.78 | -0.01 | 0.35 |
| long group | 0.68 | 0.11 | 0.74 | -0.06 | 0.37 |
| hedge 12, fixed share, memory 750 | 0.35 | -0.15 | 0.64 | 0.01 | 0.21 |
| hedge 12, fixed share, memory 250 | 0.35 | -0.21 | 0.60 | -0.03 | 0.18 |
| hedge 12, discounted, memory 750 | 0.36 | -0.29 | 0.47 | 0.06 | 0.15 |
| hedge 12 + their fades (learned) | 0.05 | -0.20 | 0.53 | -0.06 | 0.08 |
| hedge over the 3 groups | 0.43 | -0.04 | 0.66 | -0.05 | 0.25 |
| hedge over the 3 groups, pooled over the 4 ETFs | 0.45 | 0.02 | 0.63 | -0.06 | 0.26 |

- **Four-ETF equal-risk book:** hedge 0.41 against 0.57 for equal weight, a
  difference of -0.16. The stationary block bootstrap gives a 95 % CI of
  [-0.32, 0.03], so the hedge is probably worse and very unlikely to be
  better. This is borderline; it is not a significant loss. From bar 756,
  with the slowest EWMAC not yet formed, the gap was -0.19 with a CI of
  [-0.36, -0.03].
- **What did not help.** None of these variants closed the gap:
  - rescaling the experts to equal magnitude, or making all of them binary;
  - zero costs;
  - scoring the learner on the traded open-to-open return;
  - applying the trade weight (cash option) as the ladders do. This made the
    gap worse (-0.25).
- **The slow indicators carry the edge.** On their own, the medium and long
  experts (EWMAC 16/64 to 64/256, MA 20/100 and 50/200) are at 0.37-0.44,
  above equal weight. The short ones lose on every ETF except USO. Picking
  them, though, is hindsight on these four series.

## Why the learner cannot win here

1. **Trend experts are highly correlated.** Equal weight of them is already
   close to the best one: on planted series where one horizon really
   dominates, the best expert beats equal weight by only 0.07-0.3 Sharpe.
   That gap is the most a learner can gain, before what it pays for
   switching.
2. **The gap is smaller than the noise.** On ten years of one asset a
   Sharpe has a standard error of about 0.35. An expert's year-to-year rank
   persists only weakly (Spearman 0.09-0.30 across the scored years). So
   the learner keeps moving toward last year's winner, and that loses more
   to churn and lag than it gains.
3. **Planted series confirm it.** The series have a hidden AR(1) drift that
   favours one horizon, 2700 bars, 6 seeds and no costs:

   | case | equal weight | hedge | best expert in hindsight |
   |---|---|---|---|
   | slow drift (half-life 250) | 1.51 | 1.43 | 1.58 |
   | fast drift (half-life 15) | 0.57 | 0.59 | 0.88 |
   | horizon switches every 750 bars | 1.11 | 1.03 | 1.26 |

   Even when the data is built for it, the hedge only ties equal weight. The
   learner is not broken: with 2700 bars it cannot tell which horizon is
   best.

## What follows

- On daily single-asset data, combine trend horizons with **fixed equal
  weights**, possibly tilted to the slow end decided in advance, not
  learned. This is what the forecast channels already do: an equal-weighted
  Schmidhuber kernel over 16-128 bars as a prior.
- The hedge can only earn its place where the experts really differ and the
  difference lasts long relative to the data. Examples are a fade edge
  against a trend edge on a calendar spread or intraday bars, or a
  multi-asset book where one learner sees many series.
