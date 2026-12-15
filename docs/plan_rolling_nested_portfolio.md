# Plans: (A) rolling-lookback nested portfolio, (B) SearchCast-style forecast family

Status: **Part A implemented** (see §A0 for where the code departs from the
plan below and why); part B is a plan only. Part A is §1-§10, part B is §B1-§B10.

# Part A: rolling-lookback nested portfolio as a robustness check

## A0. Review before implementation: issues found and how they were resolved

1. **Turnover formula vs "cash -> book counts as 1".** `0.5 * sum |dw|` over
   names gives 0.5 for cash -> book, not 1, and book -> cash was undefined.
   Implemented with cash as a leg of its own (weight `1 - sum w`): cash ->
   book = book -> cash = 1, cash -> cash = 0. Turnover is per re-selection
   from the 2nd period on (the first build is not a change).
2. **Manifest v2 would have broken old runs.** `load_run` rejected any
   version but the current one, so "bump to 2" contradicted "old runs still
   load". It now reads `READABLE_VERSIONS = (1, 2)`; `--replay all` replays
   only the targets a run has (`available_targets`); naming
   `nested_rolling` on a run without it is a clear error.
3. **Bootstrap block on intraday data.** `annualized_sharpe` works on
   session returns there, so the paired bootstrap resamples sessions and a
   block of "`test` bars" must be converted to observations
   (`test * n_obs / n_bars`). Number of resamples = the run's `--n-boot`.
4. **Ruin inside a rolling lookback.** The truncated `hist[c]` cannot see
   a ruin before the lookback. A ruin is an account state, not evidence, so
   in rolling mode it is read off all the OOS history so far (expanding mode
   is unchanged, bit for bit).
5. **Lookback below 60 bars** would skip boundaries the headline does not,
   so the two curves would cover different bars (the `benchmark_stats`
   "assert the indexes match" would fire). `walk_forward_portfolio` refuses
   `lookback_bars < 60`; the guard is `L >= max(60, MIN_WINDOWS * test)`.
   Embargo does not enter: the test windows tile the OOS history, so a
   lookback ending on a boundary holds exactly `floor(L / test)` windows.
   `benchmark_stats` computes a separate rolling benchmark period instead of
   asserting, should the indexes ever differ.
6. **"Byte-identical headline" vs adding "(lookback: all OOS history so far)"
   to the headline line.** Both cannot hold. The headline line is left
   exactly as it was (with the check on or off); the robustness subsection
   says the headline uses all OOS history, and the chart label changes only
   when the rolling curve is drawn.
7. **"First date at which the lookbacks differ"** was two things. The report
   gives both: where the lookback first binds (shorter than the history so
   far) and the first period whose book (names or weights) differs.
8. **`--nested-lookback` in the shared parser** would give
   `etf_dashboard.py research` a flag it ignores. It is a `main.py` flag;
   the pipeline reads it with a default of off.
9. Found in the final review: with no nested period at all the check
   printed a table of NaNs and a "lookback-insensitive" verdict (now: one
   line saying there is nothing to compare); `--n-boot 0` crashed the
   bootstrap (now: the gap is reported untested); `--replay nested_rolling`
   with the check off failed only after the whole run (now: before it); a
   stale `nested_lookback_check.png` from an earlier run in the same `--out`
   survived a run with the check off (now removed). The correlation is
   per-bar (per-session for the Sharpe), so the report no longer calls it
   "daily".
10. `portfolio_returns.csv` columns are outer-aligned with NaN padding and
   read back with `dropna` (as static/nested already were), not "NaN-free".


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

---

# Part B: a SearchCast-style linear forecaster as a new family

Source: <https://github.com/SakanaAI/SearchCast> (Apache-2.0), paper
"How Good Can Linear Models Be for Time-Series Forecasting?" (arXiv
2606.27282). Read: README, `optuna_ridge.py`, `requirements.txt`. **Not
read:** the paper and project page (blocked by this environment's network),
so its benchmark numbers are unverified here and must be checked before
step B9.5.

## B1. What SearchCast is

- **Not** an LLM, a neural net or a pretrained model. It is closed-form
  **ridge regression on the last `lookback` values of each series**,
  predicting up to 720 steps ahead (point forecasts only, no distribution).
- The "search" is **Optuna (TPE) over the preprocessing and
  hyperparameters**: lookback 32-2048, a local/global normalisation mix
  (`local_ratio`), scaler (mean/std or median/IQR), input noise
  augmentation (none / Gaussian in time / FFT amplitude-phase), and the
  ridge alpha from a log grid. Selection is on a validation split; the test
  split is not used in the search.
- Claim (repo tagline): "Ridge regression, with its preprocessing tuned,
  matches the deep models", on ETT, weather and exchange-rate benchmarks.
  No trading data, no P&L or Sharpe.
- Code form: a single script (`python optuna_ridge.py --input_csv ...`),
  not an importable library; needs `torch`, `optuna`, `scikit-learn`; the
  batched solver calls `torch.cuda.mem_get_info` unconditionally, so the
  default path likely needs a GPU. One commit, no releases.

## B2. Does it make sense here?

**As a dependency or a drop-in: no.** **As one idea, re-implemented inside
the existing forecast machinery: yes, as a cheap, clearly-scoped
experiment**, with low prior expectations on daily ETFs.

Reasons:

1. **Objective mismatch.** SearchCast minimises MSE of future *levels* on
   smooth, seasonal, high-SNR series (temperature, load). For a price, the
   MSE-optimal linear forecast of the level is essentially the last value
   (on the exchange-rate benchmark, naive persistence is famously hard to
   beat). That forecast has no trading content. What we need is the sign and
   size of the next *return* in units of its volatility, which is exactly
   the target the existing `forecast` channel already uses.
2. **SNR.** The repo's own forecast notes (`strategy.py`, "The forecast
   channels") work this out: a daily trend has a per-bar IC around 0.02, a
   coefficient needs ~10,000 bars to be told from zero, and with the
   forecast-to-position gain (~40) coefficient noise *is* position noise.
   SearchCast's lookbacks of 32-2048 free coefficients would turn that into
   churn. Any version here must use strong shrinkage and few lags.
3. **Hidden search = uncounted trials.** Running Optuna inside each
   walk-forward window would be a second optimiser whose trials PBO, the
   Deflated Sharpe and the Reality Check never see. Every tuned knob must
   instead be a grid parameter of the template, optimised by the existing
   walk-forward (`param_grid_for`), so it is charged for.
4. **Overlap with what exists.** `online_forecast` is already a ridge
   regression (discounted, toward a prior, refit every bar) on
   volatility-normalised trend kernels. What SearchCast would add is only a
   **free autoregressive lag structure** (raw lagged returns, chosen
   lookback and shrinkage) instead of the fixed kernel features. That is a
   legitimate, distinct hypothesis (short-horizon autocorrelation patterns
   that a smooth kernel cannot represent), most plausible on spreads and
   intraday bars, least on daily ETFs.
5. **Pieces that do not carry over:**
   - Gaussian input-noise augmentation on a linear model is, in
     expectation, the same as a larger ridge penalty (Bishop 1995), so the
     penalty grid already covers it.
   - FFT augmentation and multi-hundred-step horizons have no use for a
     one-bar-ahead position.
   - Level normalisation (subtracting a window mean) would remove drift;
     the repo builds everything on price *differences* so spreads that
     cross zero work. Keep that.

## B3. Cleanest way to add it

A **new forecast channel type** that reuses the forecast pipeline end to
end and changes only the feature matrix, plus a **new family** in
`generator.FAMILIES`. No new dependency, no new engine path.

Why this is the cleanest:

- `FORECAST_CHANNELS` is already wired through every layer: the stance
  entry (`strategy.py:3445`), warm-up (`walkforward.py:86`), the empty grid
  (`generator.param_grid_for`), live trading (`live.py:260`) and
  `forecast_diagnostics`. A new member inherits all of it.
- The target `y_t`, the causal rule (`s <= t - 2`), the discounted ridge
  `_fc_ridge_fast` (numba), the position mapping (`SR_FULL`) and the
  no-trade buffer (`FC_BUFFER`) are exactly what an AR forecaster needs.
- The exact-window property (`forecast_warmup` bars reproduce a
  full-history run) holds if the new features are exact-window too, which
  lagged, sigma-normalised differences are.

## B4. Design of the `forecast_ar` channel

Name: `forecast_ar`, short `far`. In `strategy.py`:

- **Features** (one column per lag `k = 0..ar_lags-1`):
  `x_k(t) = (C[t-k] - C[t-k-1]) / sigma_t`, clipped to ±4, with `sigma_t`
  the existing `_fc_sigma_fast(c, SIGMA_N)`. This is SearchCast's local
  normalisation (divide by the window's own scale) on differences.
  Optionally (switch, default off) add an intercept column; off by default
  because a free intercept on daily data is a learned drift bet.
- **Target, causality, solver:** unchanged (`_forecast_features`' `y`,
  `_fc_ridge_fast` over `FC_MEMORY` pairs with discount `FC_HORIZON`).
- **Prior:** `beta0 = 0` for every lag, precision `ar_lambda` pseudo-bars
  (the ridge alpha). No fixed coefficients.
- **Direction logic:** only `learned` is meaningful (there is no trend
  prior to keep or drop). Validate in `StrategyTemplate.__post_init__`:
  `forecast_ar` requires `direction_logic == "learned"` and the `stance`
  entry (the latter already enforced for all forecast channels).
  - Considered: a `trend` variant = AR lags plus the `SLOW` kernel fixed at
    `B_TREND`. Deferred to B10; it mixes two hypotheses in one trial.
- **Position and buffer:** unchanged.
- **Warm-up:** `forecast_warmup("forecast_ar", ...)` =
  `SIGMA_N + ar_lags + 2 + FC_MEMORY`, plus `FC_SETTLE` in
  `walkforward.warmup_bars` as for the other forecast channels. Because
  `ar_lags` is a grid parameter, the warm-up must read it from the
  template (today it depends only on channel type and direction): change
  the signature to take the template (or `ar_lags`) and update the two
  call sites. The grid's longest warm-up already governs the window start
  (`optimize_window`), so no other change.
- **Caching:** the `_cached` key must include `ar_lags` and `ar_lambda`.

New `StrategyTemplate` fields: `ar_lags: int = 20`,
`ar_lambda: float = 2500.0`. Ignored by every other channel.

## B5. Grid (what replaces Optuna)

In `generator.GRIDS`, following the `(default, finer, longer)` pattern:

| param | default | wide adds | rationale |
|---|---|---|---|
| `ar_lags` | 5, 20 | 1, 2, 10, 40, 60 | a week to three months of daily lags; cap 60 (B7) |
| `ar_lambda` | 2500, 10000 | 500, 1000, 50000 | prior sd 0.02 and 0.01 per lag (the repo's own scale); 500 = weak, 50000 = near zero |

`param_grid_for`: for `forecast_ar` return `{"ar_lags": ..., "ar_lambda":
...}` (today it returns `{}` for every forecast channel). Default lattice =
4 trials per template; wide = 7 x 5 = 35. Both are counted by PBO / DSR /
Reality Check like any other grid. Plateau selection works because both
are ordered lattices.

## B6. Family

In `generator.FAMILIES`, a new entry and docstring line:

```python
"forecast_ar": dict(
    direction_logics=["learned"],
    channel_types=["forecast_ar"],
    entry_styles=["stance"],
    exit_styles=["channel"],      # placeholder, as in online_forecast (the stance has no exit)
    regimes=[("er", "none")],
    vol_filters=[False],
    bias_filters=["none"],
    sides=["both"],
),
```

One template; the walk-forward searches lags x lambda.

- **Not** added to `full` (excluded like the other forecast channels) and
  **not** merged into `online_forecast`, so that family's registered
  results and trial counts stay comparable.
- `_SHORT["forecast_ar"] = "far"`; `CHANNEL_TYPES` / `FORECAST_CHANNELS`
  gain it; `--family forecast_ar` comes for free from `choices=list(FAMILIES)`.
- `--sides long_only/short_only` works through the existing
  `forecast_stance`.

## B7. Cost and numerics

- `_fc_ridge_fast` re-solves a `d x d` system every bar over `FC_MEMORY`
  pairs: roughly `T * (FC_MEMORY * d^2 + d^3)`. At `d = 60`, `T = 5000` that
  is ~1e10 flops per run per grid point. Acceptable with numba, but measure
  it first (step B9.1). `d = 250` would be ~17x worse per bar and is
  excluded from the grid.
- If too slow: (a) refit every `k` bars and hold the coefficients between
  (keeps causality; changes results, so it becomes part of the design and
  must be the same in live), or (b) a rank-one rolling update of `X'WX`
  re-anchored window by window to keep the exact-window property. Prefer
  (a) for simplicity if needed.
- Ill-conditioning is not a concern at these penalties (the prior
  precision is added to the diagonal).

## B8. Tests (`tests/test_forecast.py`, `tests/test_templates.py`)

1. Causality: changing bars after `t` does not change the position at `t`
   (same test as the existing forecast channels, parametrised).
2. Exact warm-up: a run started `forecast_warmup + FC_SETTLE` bars before a
   window matches the full-history run on that window to the last digits.
3. Recovery: on a synthetic AR(2) return process with a known IC (e.g.
   0.15 at lag 2), the learned coefficients converge near the truth and
   the position earns a positive Sharpe; on a random walk the mean
   absolute position stays small at `ar_lambda = 2500` (shrinkage works).
4. Very large `ar_lambda` -> position ~0 everywhere.
5. Invariance: adding a constant to the series, or using a spread that
   crosses zero, gives the same features and position.
6. Template validation: `forecast_ar` with `trend`, or a non-stance entry,
   raises.
7. `param_grid_for` returns the two-parameter lattice; other forecast
   channels still return `{}`.
8. Family size and names (`generate_templates("forecast_ar")` -> 1
   template, name contains `far`).
9. Replay and live: a `forecast_ar` template round-trips through
   `save_run` / `--replay` and `live.py` produces the same target as the
   backtest on the last bar.

## B9. Implementation and evaluation order

1. Benchmark `_fc_ridge_fast` at `d = 5, 20, 60` on 5,000 bars; decide on
   B7 (a) or not.
2. `strategy.py`: channel constant, features, spec, warm-up signature,
   template fields and validation; tests 1-6.
3. `generator.py`: grid, `param_grid_for`, family, short name; tests 7-8.
4. `walkforward.py` / `live.py` / `replay.py`: warm-up call sites and any
   channel lists; test 9.
5. **Read the paper** (allow the host, or the user provides it) and note
   anything that changes B4/B5 (e.g. their best lookback/alpha ranges on
   the exchange-rate set).
6. **Pre-registered evaluation**, written into
   `docs/forecast_ar_study.md` *before* running:
   - development data: the usual SPY / TLT / GLD / USO 2016-2026, plus one
     spread and one intraday series (where short-lag structure is
     plausible);
   - hold-out, run once at the end: 2007-2015 of the same ETFs and QQQ IWM
     IEF SLV UNG FXE FXY FXB FXA (the hold-out named in `generator.py`);
   - comparison: `forecast_ar` vs `online_forecast` (learned) vs buy & hold,
     on the nested walk-forward Sharpe, with the bootstrap interval of the
     difference; plus the daily-return correlation of `forecast_ar` with
     the existing families (a weak but uncorrelated stream can still earn a
     portfolio slot);
   - **keep criterion:** on the hold-out, nested Sharpe above buy & hold on
     at least half the series and not worse than `online_forecast`
     (interval containing or above 0), **or** correlation below 0.3 to every
     existing family with a positive nested Sharpe. Otherwise the channel
     stays in the code as a switch (like `forecast_ctx`) but the family is
     documented as "no edge found" and left out of default runs.
7. README / `generator.py` docstring update with the outcome.

## B10. Deferred / out of scope

- Multi-step target (SearchCast's horizon grouping): `y` = mean of the next
  `h` normalised returns. Smoother target, but overlapping labels need
  `s <= t - h - 1` and a re-derived warm-up. A v2 switch if v1 shows
  anything.
- A `trend` variant (AR lags + fixed `SLOW` prior), and AR lags as extra
  columns of `forecast_ctx`.
- Cross-asset lags (other series as regressors): breaks the one-frame
  template model.
- Taking the SearchCast code or Optuna as a dependency: rejected (B2.3,
  torch/GPU, not a library).
- Interaction with part A: none, beyond adding candidates to the nested
  selection when the family is run.
