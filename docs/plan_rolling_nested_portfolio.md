# Plan: rolling-lookback nested portfolio as a robustness check

Status: **plan only, not implemented.**

## 1. Goal

Today the nested walk-forward portfolio (`portfolio.walk_forward_portfolio`)
re-selects templates at every test-window boundary using **all** out-of-sample
history realised so far (an expanding lookback, `portfolio.py:282`):

```python
hist = rets.loc[: start - pd.Timedelta(nanoseconds=1)]
```

The causal evidence filter (`_causal_filter`) likewise counts trades, live
windows and Pardo/WFE over every window that ended before the boundary.

We add a second nested portfolio that is identical in every respect except
that the selection only sees the **last `--train` bars** of OOS history (a
rolling lookback), and report it next to the existing one.

Ground rules, fixed before seeing any result:

- **The expanding nested portfolio stays the headline.** Its numbers, its
  wording ("This is the honest number"), its bold row in the benchmark table,
  the dashboard, the risk scale and `--replay nested` do not change.
- **The rolling one is a robustness check.** It is never bolded, never called
  "honest", and the report says explicitly that the headline is not switched
  to whichever lookback scores better (doing so would be another selection
  step over the OOS history).
- **One difference only.** Same candidate pool, `min_sharpe`, `MIN_TRADES`,
  `MIN_WINDOWS`, Pardo/WFE options, `select_method`, `max_strategies`,
  `corr_ceiling`, `weighting`, `min_history_windows`, boundaries, ruin rule.
  Only the lookback differs.

## 2. Semantics of the rolling lookback

At boundary `start`, with lookback `L` bars:

1. **Returns:** `hist = rets.loc[:start - 1ns].iloc[-L:]`. Sharpe filter,
   correlation/cluster selection and HRP/equal weights all use this `hist`.
2. **Window evidence:** `_causal_filter` uses only windows with
   `test_end < start` **and** `test_start >= hist.index[0]` (the window's OOS
   period lies entirely inside the lookback), and passes the same truncated
   `hist[c]` to `summarize_walk_forward`. Returns and evidence then describe
   the same bars; mixing a rolling Sharpe with cumulative trade/window counts
   would make the comparison about two things at once.
   - Alternative considered: count windows that merely *overlap* the
     lookback. Rejected: a window half outside would contribute trades that
     are not in `hist`.
3. **Unchanged:** the 60-bar minimum, `min_history_windows`, the
   `close_after_ruin` rule, and the order of operations.
4. **When it equals expanding:** while the OOS history so far is `<= L` bars
   the two selections are identical by construction. With the defaults
   (`--train 500 --test 125`, `min_history_windows=4`) the first selection
   already has 500 bars, so the two diverge from the 2nd re-selection on.
   The report states the first date at which the lookbacks differ.

### Feasibility guard

With rolling evidence the filter needs `MIN_WINDOWS` whole test windows
inside the lookback, i.e. `L >= MIN_WINDOWS * test` (375 bars at the
defaults; boundaries + embargo can make it slightly more). If `L` is below
that (or below 60 bars) every period would be cash. Behaviour:

- `main` prints a warning and the report says "rolling check not run:
  lookback L bars cannot hold MIN_WINDOWS=3 test windows of T bars"; the
  rolling curve is skipped (not silently shown as flat cash).
- A unit test covers this path.

## 3. Interface

### `portfolio.walk_forward_portfolio`

- New keyword `lookback_bars: int | None = None`. `None` = current
  expanding behaviour, bit-for-bit (regression test, §7).
- `_causal_filter` gets a `hist_start` argument (or derives it from
  `hist.index[0]`) for the window-inclusion rule in §2.2; with
  `lookback_bars=None` it behaves exactly as now.
- Each `selections` log entry gains `hist_start` and `n_hist_bars` (both
  versions), so the report and replay can show what each choice saw.
- Return dict gains `lookback_bars` (None or int).

### `pipeline`

- `build_portfolios` keeps its `(port, nested)` signature so
  `etf_dashboard.py` and existing tests are untouched.
- New `build_rolling_nested(results, rets, args) -> dict | None`, calling
  `walk_forward_portfolio` with the **same arguments as `build_portfolios`**
  plus `lookback_bars`. Shares one helper that builds the common kwargs, so
  the two cannot drift apart. Returns `None` when disabled or infeasible.
- New `selection_diagnostics(nested, nested_rolling) -> dict`, see §4.
- `benchmark_stats(..., nested_rolling: dict | None = None)` adds
  `out["nested_rolling"] = curve_stats | against_benchmark`, or `None`.
  Both nested curves start at the same boundary, so they share
  `buy_hold_nested_period`; assert the indexes match (if a future change
  breaks that, add a separate `buy_hold_nested_rolling_period`).

### CLI (`pipeline.py` argument parser)

`--nested-lookback {train,off,<int>}`, default `train`:

- `train` -> `L = args.train` (the user's question: same length as the
  training sample),
- `<int>` -> that many bars,
- `off` -> no rolling check (pre-change output, plus nothing else).

Name says what it affects; help text says "robustness check only; the
headline nested portfolio always uses all OOS history so far". Note that
`--anchored` still only affects parameter optimisation.

## 4. Diagnostics computed for both curves

Per curve:

- Sharpe, CAGR, max drawdown, final equity, beta / corr / info ratio vs the
  benchmark over the nested period (existing `curve_stats` /
  `against_benchmark`).
- Number of re-selections, number of cash periods.
- **Turnover per re-selection:** `0.5 * sum_i |w_new_i - w_old_i|` over the
  union of names (0 = unchanged book, 1 = full replacement); report mean and
  max. Cash -> book counts as 1.
- Mean number of names held.

Between the two:

- **Selection overlap per period:** Jaccard `|A∩B| / |A∪B|` of the selected
  sets (1 when both are cash), mean over periods, and the share of periods
  with identical selections.
- **Daily-return correlation** of the two curves over the common bars.
- **Sharpe difference** rolling minus expanding, with a 90 % stationary
  block-bootstrap interval on the paired daily returns (reuse the bootstrap
  in `robustness.py` if one fits; otherwise a small helper with fixed seed
  and block length ≈ `test` bars). Purpose: show whether the gap is
  distinguishable from noise, not to pick a winner.
- First date at which the two lookbacks differ (§2.4).

Interpretation text (fixed thresholds, written into the report verbatim):

| condition | text |
|---|---|
| bootstrap interval contains 0 | "Lookback-insensitive: the result does not depend on how much history the selection uses." |
| interval > 0 (rolling better) | "The templates' edge looks time-varying: recent history selected better. The headline stays the expanding version, chosen before the run; treat the gap as a warning about regime dependence, not as a reason to switch." |
| interval < 0 (rolling worse) | "The edge looks persistent: a shorter lookback only added estimation noise and turnover." |

Plus, regardless: if rolling mean turnover > 1.5x expanding, a line that the
nested curves ignore switching costs and the rolling one is the more
exposed.

## 5. Chart

### Plot 1 (existing `oos_equity` figure in `main._report`)

- Unchanged: grey templates, selected templates, black static, **red dashed
  expanding nested (width 3.0)**, benchmark.
- Added: rolling nested as **dark-orange dotted, width 2.0**, label
  `PORTFOLIO (nested, rolling {L}-bar lookback - robustness check)`.
  Thinner and lighter than the headline so the hierarchy is visible.
- Expanding label becomes
  `PORTFOLIO (nested walk-forward selection, all OOS history - headline)`.
- Legend order: static, nested headline, nested rolling, benchmark, then
  templates.

### Plot 2 (new `nested_lookback_check.png`)

Only when the rolling check ran. Two stacked panels, shared x axis:

1. Equity of both nested curves (same styles as above) and the benchmark
   over the nested period, all starting at 1. Vertical faint lines at
   re-selection dates; a marker at the first divergence date.
2. Per period bars: selection overlap (Jaccard, 0-1) and, as a line on a
   secondary axis, the rolling-minus-expanding period return.

Title states which one is the headline. Linked from the report.

## 6. Report (`report.md` written by `main._report`) and console

### Portfolio section

- Static line: unchanged.
- Expanding nested line: unchanged text ("This is the honest number."),
  adds "(lookback: all OOS history so far)".
- New subsection **"Robustness check: rolling lookback ({L} bars)"**:
  - one-paragraph explanation: what differs, that it is not the headline,
    why (choosing the better of two curves after the fact is selection);
  - a small table, both curves as rows: Sharpe, CAGR, max DD, final equity,
    re-selections, cash periods, mean/max turnover, mean names;
  - Sharpe difference with bootstrap interval, daily-return correlation,
    mean overlap, share of identical periods, first divergence date;
  - the interpretation sentence from §4;
  - link to `nested_lookback_check.png`.
  - If infeasible/disabled: one line saying so and why.
- **Re-selection log** becomes a table:
  `period start | expanding: templates | rolling: templates | overlap | turnover (exp / roll)`.
  With the check off it keeps the current bullet format.

### Benchmark table

After the existing bold nested row, add (not bold):
`| nested portfolio, rolling {L} (robustness) | nested period | Sharpe | CAGR | max DD | beta | corr | info ratio |`.
The verdict sentence ("The honest portfolio Sharpe ... is BELOW/above ...")
stays about the expanding curve only; add one sentence giving the rolling
Sharpe vs the benchmark for context.

### "How to read this"

New bullet: "Rolling-lookback check: a large gap between the two nested
curves means the result depends on how much history the selection uses.
The headline is fixed in advance as the expanding one; do not switch to the
better-scoring lookback."

### Console (`_print_benchmark`)

One extra line after the nested line:
`nested rolling-{L} check: Sharpe x.xx (diff +y.yy, 90% CI [a, b]), overlap z%`.

## 7. Persistence and replay

- `replay.save_run` / `run_manifest`: add `nested_rolling` block
  (`lookback_bars`, `sharpe`, `n_bars`, `selections`) when the check ran;
  `portfolio_returns.csv` gains a `nested_rolling` column (NaN-free
  alignment as the other two). `_needed_templates` includes its selections.
- Bump `MANIFEST_VERSION` to 2; `load_run` treats a missing
  `nested_rolling` as "not run", so old runs still load and replay.
- `replay.TARGETS` gains `nested_rolling`; `_nested_periods(run, key)`
  generalised to read either block. `--replay all` includes it when present.
  Replay must reproduce the stored rolling returns to the last digit like
  the other targets.

### Out of scope for this change

- `etf_dashboard.py` / `dashboard_html.py`: unchanged (they consume
  `build_portfolios`, whose signature is kept). The risk scale stays on the
  expanding curve. Showing the rolling Sharpe there is a possible follow-up.
- `live.py`: unchanged; live selection keeps the expanding rule.
- Switching costs inside the nested curves: not added; turnover is reported
  instead.
- A grid of lookbacks: deliberately not added (more variants = more implicit
  selection). Only `train` (or one user-given number).

## 8. Tests

`tests/test_pipeline.py` (portfolio layer):

1. `lookback_bars=None` reproduces the current output exactly (returns,
   selections, weights) on the existing fixtures.
2. `lookback_bars >= len(rets)` equals expanding.
3. Causality: perturbing returns older than `L` bars before a boundary does
   not change that boundary's rolling selection, but does change the
   expanding one (fixture where it matters).
4. Window evidence: a window whose OOS period starts before `hist.index[0]`
   is not counted; one fully inside is.
5. Infeasible lookback (`L < MIN_WINDOWS * test`) -> `build_rolling_nested`
   returns `None` and a warning is emitted.
6. Same start/index as expanding; ruin rule applies independently.
7. Turnover and Jaccard helpers on hand-built selections (cash periods,
   identical periods, full replacement).

`tests/test_main.py`:

8. With the default flag the report contains the robustness subsection, the
   extra benchmark row (not bold), the comparison PNG exists, and the
   headline text and bold row are byte-identical to `--nested-lookback off`.
9. `--nested-lookback off` produces no rolling row/plot.
10. `benchmark_stats` with `nested_rolling` fills the new key; without it
    is `None`.

`tests/test_replay.py`:

11. `--replay nested_rolling` reproduces the stored rolling curve.
12. A version-1 manifest (no `nested_rolling`) still loads and replays.

`tests/test_dashboard.py`: unchanged and must pass untouched (guard that
the dashboard path is not affected).

## 9. Implementation order (one commit each)

1. `portfolio.py`: `lookback_bars`, `_causal_filter` window rule, log fields;
   tests 1-4, 6.
2. Diagnostics helpers (turnover, overlap, Sharpe-difference bootstrap);
   test 7.
3. `pipeline.py`: CLI flag, `build_rolling_nested`, shared kwargs helper,
   feasibility guard, `benchmark_stats`; tests 5, 10.
4. `main.py`: chart changes, new comparison plot, report sections, console
   line; tests 8-9.
5. `replay.py`: manifest v2, CSV column, replay target; tests 11-12.
6. README: short paragraph on the check and the flag.

Run the full test suite after each step; check one synthetic run end to end
(`python main.py` defaults) and inspect both PNGs and `report.md` by eye.

## 10. Open questions (decide before step 3)

- Default on (`train`) or off? Plan assumes **on**, since it is cheap
  (re-uses the walk-forward results, only re-runs selection).
- Bootstrap block length and number of resamples (proposal: block = `test`
  bars, 2000 resamples, seed fixed in the config).
- Whether the turnover warning threshold (1.5x) should be configurable.
