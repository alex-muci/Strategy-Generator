"""
robustness.py
-------------
Backtest-overfitting diagnostics, mostly from Marcos Lopez de Prado,
"Advances in Financial Machine Learning" (AFML, 2018), plus the two
Monte Carlo checks financial-hacker.com keeps recommending.

A single walk-forward path is ONE realisation. With a strategy
GENERATOR the danger is not a bad path, it is the selection step:
pick the best of hundreds of templates on their "out-of-sample" curves
and the curves are not out-of-sample any more. These tools quantify
how much of what we see can be explained by that selection alone.

  trial_returns            per-bar returns of every grid point of a template
                           over the full history (the T x N "trials matrix")
  cpcv                     Combinatorial Purged Cross-Validation (AFML ch. 12):
                           many backtest PATHS, not one, with purge/embargo
  cscv_pbo                 Probability of Backtest Overfitting via CSCV
                           (Bailey, Borwein, Lopez de Prado, Zhu 2015; AFML 11.6)
  probabilistic_sharpe_ratio / deflated_sharpe_ratio   (AFML ch. 14/15)
  min_backtest_length      how long a track record is needed for N trials
  bootstrap_sharpe_pvalue  stationary-bootstrap Monte Carlo p-value for one
                           strategy (financial-hacker "Montecarlo Reality Check")
  reality_check            White's (2000) Reality Check for the best of a family
  hrp_weights              Hierarchical Risk Parity (AFML ch. 16) for the portfolio
"""

from __future__ import annotations
from itertools import combinations
from math import comb
import numpy as np
import pandas as pd
from scipy.stats import norm, skew as _skew, kurtosis as _kurtosis
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

from strategy import (backtest, periods_per_year, compound, RESEARCH_EQUITY, session_starts, aggregate_sessions,
                      session_frame, observations, observations_per_year)
from walkforward import plateau_pick, walk_forward, grid_combos, score_stats, warmup_bars

EULER_GAMMA = 0.5772156649015329


# --------------------------------------------------------------------------
# trials matrix
# --------------------------------------------------------------------------

def trial_returns(df: pd.DataFrame, tpl, combos: list, initial_equity: float = RESEARCH_EQUITY,
                  with_trades: bool = False):
    """Backtest every param combo over the FULL history, on FIXED capital.
    Returns (R, E): float array T x N of per-bar returns and int8 array
    T x N flagging bars on which a trade was opened. With `with_trades=True`
    also P, float T x N holding each closed trade's P&L on its exit bar (what
    cpcv needs to score a trade-level profit factor), and X, int8 T x N
    flagging exit bars (what cpcv needs to embargo trades that are still open
    after a test group; see `train_masks`).

    The strategy is path-dependent, so a block cut out of R can start in the
    middle of a trade. That is serial dependence, not look-ahead; see the
    README ("Known approximations") for why cpcv's `purge_bars` stays at 0.

    Fixed capital (`backtest(..., fixed_capital=True)`): every entry is sized
    on `initial_equity`, never on the equity the run has reached, and a
    bar's return is its P&L over `initial_equity`. On a compounding account
    the P&L of a held-out test block would change every later size -- with
    whole units, every later contract count, indefinitely, far beyond any
    embargo -- so the "training" returns after it would carry the test
    block's prices. At fixed capital a return depends on the prices of the
    trade it belongs to and nothing else, and the embargo (`cpcv_embargo`,
    `train_masks`) keeps every training row that a test-group price could
    still steer (an indicator, a resting order, a trade carried out of the
    group) out of training. What it cannot remove is that WHICH trades a
    trial takes after the embargo can differ (it was still busy, or not, when
    a signal came): a different trade on clean prices, not information about
    the test period (README, "How the evaluation is made robust"). Ruin is
    off for the same reason as the compounding (it is an account state)."""
    T, N = len(df), len(combos)
    R = np.zeros((T, N))
    E = np.zeros((T, N), dtype=np.int8)
    P = np.zeros((T, N)) if with_trades else None
    X = np.zeros((T, N), dtype=np.int8) if with_trades else None
    for j, params in enumerate(combos):
        res = backtest(df, tpl.with_params(**params), initial_equity=initial_equity, fixed_capital=True)
        R[:, j] = res["returns"].to_numpy()
        E[:, j] = res["entries"]
        if with_trades:
            for t in res["trades"]:
                k = df.index.get_loc(t["exit_date"])
                P[k, j] += t["pnl"]
                X[k, j] = 1
    return (R, E, P, X) if with_trades else (R, E)


def cpcv_embargo(tpl, combos: list) -> int:
    """The fixed part of the CPCV embargo after each test group: how far back
    a DECISION can reach -- the longest warm-up any grid point of `tpl` needs
    (walkforward.warmup_bars: channels and exits, EMA settling, the regime /
    volatility / bias filters, and the online learner's whole ~410-bar memory
    for a hedge channel or a learned direction), plus, for a pullback entry,
    how long its resting limit order lives (it can fill well after the break
    that placed it). Training bars closer than that after a test group are
    traded on indicators that still carry the test group's prices.

    This is only half of the embargo: a TRADE open on the last embargoed bar
    carries the test period's path (its entry, stop and exit) further, for as
    long as it lasts. `train_masks` extends the embargo per trial until such
    a trade has closed."""
    def one(t):
        return warmup_bars(t) + (t.pullback_valid_bars if t.entry_style == "pullback" else 0)
    return int(max(one(tpl.with_params(**p)) for p in (combos or [{}])))


def evaluate_template(
    df: pd.DataFrame,
    tpl,
    param_grid: dict,
    *,
    cpcv_groups: int = 8,
    cpcv_k: int = 2,
    cscv_partitions_n: int = 16,
    selection: str = "plateau",
    **wfa_kwargs,
) -> dict:
    """Walk-forward a template AND stress it, in one call.

    Returns the `walk_forward` dict plus:
      cpcv         : the CPCV Sharpe distribution (summary fields only)
      trial_blocks : CSCV block statistics of the trials matrix, so the caller
                     can pool PBO across a whole family without shipping every
                     T x N return matrix back from a worker process
      n_trials     : how many parameter combos were tried

    Shared by main.py (one asset) and etf_dashboard.py (several), so the two
    cannot drift apart on what "evaluated" means.
    """
    wfa = walk_forward(df, tpl, param_grid, selection=selection, **wfa_kwargs)
    combos, idx = grid_combos(param_grid)
    metric = wfa_kwargs.get("metric", "sharpe")
    R, E, P, X = trial_returns(df, tpl, combos, with_trades=True)
    # on intraday bars every Sharpe below is of session returns, as the
    # walk-forward's (None: per bar)
    sessions = session_starts(df.index)
    # CPCV stresses the SAME selection rule the walk-forward used
    cp = cpcv(R, E, idx, n_groups=cpcv_groups, k_test=cpcv_k,
              embargo_bars=cpcv_embargo(tpl, combos), selection=selection,
              metric=metric, min_trades=wfa_kwargs.get("min_trades", 5), P=P, X=X, additive=True,
              sessions=sessions)
    wfa["cpcv"] = {k: v for k, v in cp.items()
                   if k in ("path_sharpes", "path_max_dd", "n_paths", "sharpe_mean",
                            "sharpe_std", "sharpe_min", "prob_sharpe_negative",
                            "frac_flat_splits")}
    wfa["trial_blocks"] = cscv_block_stats(R, cscv_partitions_n, sessions=sessions, additive=True)
    wfa["n_trials"] = R.shape[1]
    return wfa


def _as_cols(mask: np.ndarray, N: int) -> np.ndarray:
    """A row mask (T) or a per-column mask (T x N), as T x N."""
    mask = np.asarray(mask, dtype=bool)
    return np.broadcast_to(mask[:, None], (mask.shape[0], N)) if mask.ndim == 1 else mask


def _sharpe_cols(R: np.ndarray, mask: np.ndarray, sessions: np.ndarray | None = None,
                 additive: bool = False) -> np.ndarray:
    """Annualized Sharpe of each column of R over the rows selected by mask
    (one mask for all columns, T, or one per column, T x N).

    `sessions` (strategy.session_starts; intraday data): the Sharpe of the
    selected rows aggregated per session -- summed when `additive`, else
    compounded; a session counts when any of its rows is selected -- and
    annualized by the sessions a year, as `strategy.annualized_sharpe`
    measures a series. None: per row, by the bars a year."""
    M = _as_cols(mask, R.shape[1])
    per = periods_per_year()
    if sessions is not None:
        R = aggregate_sessions(np.where(M, R, 0.0), sessions, additive)
        M = np.add.reduceat(M.astype(np.int64), sessions, axis=0) > 0
        per = observations_per_year()
    n = M.sum(axis=0)
    X = np.where(M, R, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = X.sum(axis=0) / n
        var = (np.where(M, R - mean, 0.0) ** 2).sum(axis=0) / (n - 1)
        sd = np.sqrt(var)
        sr = np.where((n >= 2) & (sd > 0), mean / sd * np.sqrt(per), 0.0)
    return sr


def _trades_inside(E, P, mask: np.ndarray, X=None) -> np.ndarray:
    """T x N: True on the exit row of each trade that lies ENTIRELY in the
    rows `mask` selects (T or T x N). A trade that runs through a test group
    (or its embargo) and exits in training must not bring the test period's
    P&L into the training score. A trial holds one position at a time; when a
    `stance` trial resizes or reverses at the open, the old trade exits and the
    new one enters on that same bar, so the k-th exit closes the k-th entry.
    Without E only the exit row is checked."""
    T, N = P.shape
    M = _as_cols(mask, N)
    if E is None:
        return M.copy()
    rows = np.arange(T)[:, None]
    entry = np.maximum.accumulate(np.where(E > 0, rows, -1), axis=0)     # T x N
    exits = (X > 0) if X is not None else (P != 0)
    both = (E > 0) & exits
    if both.any():
        for j in np.flatnonzero(both.any(axis=0)):
            ent, ext = np.flatnonzero(E[:, j] > 0), np.flatnonzero(exits[:, j])
            m = min(len(ent), len(ext))
            entry[ext[:m], j] = ent[:m]
    outside = np.vstack([np.zeros((1, N), int), np.cumsum(~M, axis=0)])   # rows not selected, up to t
    ok = entry >= 0
    e = np.where(ok, entry, 0)
    gaps = outside[1:] - np.take_along_axis(outside, e, axis=0)            # unselected rows in [entry, t]
    return ok & (gaps == 0)


def train_masks(T: int, bounds, test_groups, embargo_bars: int, purge_bars: int = 0,
                E=None, X=None) -> np.ndarray:
    """Training rows of one CPCV split: all rows but the test groups, an
    optional purge before each and an embargo after each.

    Returns a row mask (T) or, when the trades are known (E entry flags and
    X exit flags, T x N), one mask per trial (T x N) whose embargo runs on
    until the trade open on its last bar has closed: that trade was opened,
    or steered (its stop, its trail, the bar it exits on), by the test
    group's prices, so every bar of it carries them into training -- a
    channel or target exit can hold for hundreds of bars, far past any fixed
    embargo. After it closes the trial is flat, and every later decision
    reads indicators past the fixed embargo, i.e. no test-group price."""
    base = np.ones(T, dtype=bool)
    for g in test_groups:
        lo, hi = bounds[g], bounds[g + 1]
        base[max(0, lo - purge_bars):min(T, hi + embargo_bars)] = False
    if E is None or X is None:
        return base
    N = E.shape[1]
    M = np.repeat(base[:, None], N, axis=1)
    for j in range(N):
        ent = np.flatnonzero(E[:, j])
        ext = np.flatnonzero(X[:, j])
        for g in test_groups:
            e0 = bounds[g + 1] + embargo_bars          # first bar past the fixed embargo
            if e0 >= T:
                continue
            k = np.searchsorted(ent, e0) - 1          # the last entry before e0 ...
            if k < 0:
                continue
            # ... and its exit (when `stance` resizes/reverses on ent[k], ext has the
            # previous trade's exit at ent[k] too; the k prior entries own the first k exits)
            x = max(int(k), int(np.searchsorted(ext, ent[k])))
            end = ext[x] if x < len(ext) else T - 1
            if end >= e0:
                M[e0:end + 1, j] = False
    return M


def _equity_cols(R: np.ndarray, additive: bool) -> np.ndarray:
    """Growth of 1 of each column of R: summed for additive returns (P&L over
    a fixed capital, `trial_returns`), else compounded (`strategy.compound`)."""
    return 1.0 + np.cumsum(R, axis=0) if additive else compound(R)


def _drawdown_cols(eq: np.ndarray, additive: bool) -> np.ndarray:
    """Deepest fall from a running peak of each column: in units of the fixed
    capital for an additive curve (it can cross zero), else relative to the peak."""
    peak = np.maximum.accumulate(eq, axis=0)
    return (eq - peak).min(axis=0) if additive else (eq / peak - 1).min(axis=0)


def _score_cols(R: np.ndarray, E, P, mask: np.ndarray, metric: str, min_trades: int,
                additive: bool = False, X=None, sessions: np.ndarray | None = None) -> np.ndarray:
    """Walk-forward objective (walkforward.score_stats, incl. its min-trades
    rule) of each column of R over the rows selected by mask (T, or T x N for
    one mask per column). The rows are treated as one concatenated track
    record (summed when `additive`, else compounded). Without E every column
    counts as having traded enough; profit_factor needs P (trade P&L on exit
    bars). `sessions`: the Sharpe is of session aggregates (`_sharpe_cols`)."""
    N = R.shape[1]
    M = _as_cols(mask, N)
    n_tr = np.where(M, E, 0).sum(axis=0) if E is not None else np.full(N, max(min_trades, 0))
    sharpe = _sharpe_cols(R, M, sessions, additive)
    # rows left out earn 0: the concatenated track record's total and drawdown
    Xr = np.where(M, R, 0.0)
    eq = np.vstack([np.ones((1, N)), _equity_cols(Xr, additive)])
    total = eq[-1] - 1
    dd = _drawdown_cols(eq, additive)
    if metric == "profit_factor":
        if P is None:
            raise ValueError("cpcv(metric='profit_factor') needs P (trial_returns(..., with_trades=True))")
        pn = np.where(_trades_inside(E, P, M, X), P, 0.0)
        wins, losses = np.where(pn > 0, pn, 0).sum(axis=0), -np.where(pn < 0, pn, 0).sum(axis=0)
    out = np.empty(N)
    for j in range(N):
        st = dict(n_trades=int(n_tr[j]), sharpe=float(sharpe[j]), total_return=float(total[j]),
                  max_drawdown=float(dd[j]))
        if metric == "profit_factor":
            st["profit_factor"] = (wins[j] / losses[j] if losses[j] > 0
                                   else (np.inf if wins[j] > 0 else 0.0))
        out[j] = score_stats(st, metric, min_trades)
    return out


# --------------------------------------------------------------------------
# Combinatorial Purged Cross-Validation  (AFML 12.3 - 12.4)
# --------------------------------------------------------------------------

def _snap_bounds(bounds: np.ndarray, sessions: np.ndarray | None) -> np.ndarray:
    """Group boundaries moved to the nearest session start, so that no
    session is split between two groups; unchanged without sessions, or
    when there are too few sessions to keep every group non-empty."""
    if sessions is None or len(bounds) <= 2 or len(sessions) < 2:
        return bounds
    s = np.asarray(sessions)
    inner = bounds[1:-1]
    k = np.clip(np.searchsorted(s, inner), 1, len(s) - 1)
    left, right = s[k - 1], s[k]
    snapped = np.where(inner - left <= right - inner, left, right)
    out = np.concatenate([[bounds[0]], snapped, [bounds[-1]]]).astype(int)
    return out if np.all(np.diff(out) > 0) else bounds


def cpcv_paths(n_groups: int, k_test: int):
    """Map (combination index, test group) -> path id, following AFML 12.4:
    with N groups and k test groups there are C(N,k)*k/N full backtest paths.
    Returns (list of test-group tuples, dict {(c, g): path})."""
    combos = list(combinations(range(n_groups), k_test))
    n_paths = comb(n_groups, k_test) * k_test // n_groups
    next_path = {g: 0 for g in range(n_groups)}
    assign = {}
    for c, groups in enumerate(combos):
        for g in groups:
            assign[(c, g)] = next_path[g]
            next_path[g] += 1
    assert all(v == n_paths for v in next_path.values())
    return combos, assign, n_paths


def cpcv(
    R: np.ndarray,
    E: np.ndarray | None = None,
    idx: np.ndarray | None = None,
    n_groups: int = 6,
    k_test: int = 2,
    embargo_bars: int = 10,
    purge_bars: int = 0,
    min_trades: int = 5,
    selection: str = "plateau",
    metric: str = "sharpe",
    P: np.ndarray | None = None,
    X: np.ndarray | None = None,
    additive: bool = False,
    sessions: np.ndarray | None = None,
) -> dict:
    """Combinatorial purged CV of the parameter selection.

    R : T x N per-bar returns of the N parameter combos (trials)
    E : T x N entry flags (for the min-trades rule); optional
    idx : N x D lattice indices (for 'plateau' selection); optional
    metric : the walk-forward objective (walkforward.score_stats)
    P : T x N closed-trade P&L on exit bars; needed for metric='profit_factor'
    X : T x N exit flags; with E, the embargo after a test group runs on,
        per trial, until the trade open at its end has closed (train_masks)
    additive : R is P&L over a fixed capital (`trial_returns`): track records
        and paths are summed, not compounded
    sessions : row positions where a session begins (strategy.session_starts,
        intraday data): the groups are cut on session starts, so that each
        holds whole sessions, and every Sharpe (training scores, paths) is
        of per-session aggregates, as the walk-forward measures it

    The T bars are cut into n_groups contiguous groups. For every choice
    of k_test groups as the test set, the remaining groups (minus an
    embargo after each test group and an optional purge before it) are
    the training set; the trial that scores best there is applied to
    the test groups. Test-group results are stitched into
    C(n_groups,k_test)*k_test/n_groups complete backtest paths, so the
    result is a DISTRIBUTION of OOS Sharpe ratios rather than one number.
    As in the walk-forward, a split on which no trial has `min_trades`
    trades in training stays flat on its test groups (chosen trial -1).
    """
    T, N = R.shape
    bounds = _snap_bounds(np.linspace(0, T, n_groups + 1).astype(int), sessions)
    groups = [np.arange(bounds[g], bounds[g + 1]) for g in range(n_groups)]
    combos, assign, n_paths = cpcv_paths(n_groups, k_test)

    path_returns = np.full((T, n_paths), np.nan)
    chosen = np.zeros((len(combos),), dtype=int)

    for c, test_groups in enumerate(combos):
        train_mask = train_masks(T, bounds, test_groups, embargo_bars, purge_bars, E, X)
        scores = _score_cols(R, E, P, train_mask, metric, min_trades, additive, X=X, sessions=sessions)
        if not np.isfinite(scores).any():
            # nothing traded enough in training: flat, as walk_forward does
            chosen[c] = -1
            for g in test_groups:
                path_returns[groups[g], assign[(c, g)]] = 0.0
            continue
        if selection == "plateau" and idx is not None:
            best = plateau_pick(scores, idx)
        else:
            best = int(np.argmax(scores))
        chosen[c] = best
        for g in test_groups:
            p = assign[(c, g)]
            path_returns[groups[g], p] = R[groups[g], best]

    assert not np.isnan(path_returns).any(), "CPCV paths not fully covered"
    sr = np.array([_sharpe_cols(path_returns[:, [p]], np.ones(T, bool), sessions, additive)[0]
                   for p in range(n_paths)])
    max_dd = _drawdown_cols(np.vstack([np.ones((1, n_paths)), _equity_cols(path_returns, additive)]), additive)
    return dict(
        path_returns=path_returns,
        path_sharpes=sr,
        path_max_dd=max_dd,
        n_paths=n_paths,
        sharpe_mean=float(sr.mean()),
        sharpe_std=float(sr.std(ddof=1)) if n_paths > 1 else 0.0,
        sharpe_min=float(sr.min()),
        prob_sharpe_negative=float((sr < 0).mean()),
        # splits on which nothing traded enough in training (flat test
        # groups): an all-flat CPCV has P(Sharpe < 0) = 0 for lack of
        # evidence, not because the template is robust
        frac_flat_splits=float((chosen < 0).mean()) if len(chosen) else 0.0,
        chosen_trials=chosen,
    )


# --------------------------------------------------------------------------
# Probability of Backtest Overfitting  (CSCV; AFML 11.6, Bailey et al. 2015)
# --------------------------------------------------------------------------

def cscv_partitions(T: int, n_partitions: int = 16) -> int:
    """Number of CSCV blocks actually used (always even)."""
    return n_partitions if n_partitions % 2 == 0 else n_partitions + 1


def cscv_block_stats(R: np.ndarray, n_partitions: int = 16, sessions: np.ndarray | None = None,
                     additive: bool = False) -> dict:
    """Per-block sufficient statistics of a trials matrix: with these the
    Sharpe of ANY union of blocks is O(N), and a family of thousands of
    templates can be pooled without ever holding all their returns.

    `sessions` (strategy.session_starts; intraday data): the rows are first
    aggregated per session (summed when `additive`, else compounded) and the
    blocks cut on whole sessions, so the Sharpes ranked are the session ones
    the walk-forward selects on. `per_year` (in the result) annualizes them."""
    per_year = periods_per_year()
    if sessions is not None:
        R = aggregate_sessions(R, sessions, additive)
        per_year = observations_per_year()
    T, N = R.shape
    S = cscv_partitions(T, n_partitions)
    bounds = np.linspace(0, T, S + 1).astype(int)
    sums = np.stack([R[bounds[b]:bounds[b + 1]].sum(axis=0) for b in range(S)])
    sumsq = np.stack([(R[bounds[b]:bounds[b + 1]] ** 2).sum(axis=0) for b in range(S)])
    counts = np.array([bounds[b + 1] - bounds[b] for b in range(S)], dtype=float)
    return dict(sums=sums, sumsq=sumsq, counts=counts, per_year=int(per_year))


def merge_block_stats(parts: list) -> dict:
    """Pool block stats of several templates (same T and n_partitions)."""
    return dict(
        sums=np.concatenate([p["sums"] for p in parts], axis=1),
        sumsq=np.concatenate([p["sumsq"] for p in parts], axis=1),
        counts=parts[0]["counts"],
        per_year=parts[0].get("per_year"),
    )


def cscv_pbo(R: np.ndarray | None = None, n_partitions: int = 16, max_combinations: int = 20000,
             seed: int = 0, blocks: dict | None = None, per_year: int | None = None) -> dict:
    """Combinatorially Symmetric Cross-Validation.

    R : T x N per-bar returns of N trials (strategy variants), or pass
    `blocks` from cscv_block_stats / merge_block_stats instead. `per_year`
    annualizes the Sharpes (default: the blocks' own, else the bars a year;
    pass the sessions a year for an R of session returns). PBO itself is
    rank-based: only the reported Sharpes depend on it.
    The rows are split into n_partitions contiguous blocks; for every
    way of choosing half the blocks as in-sample (IS) the best IS trial
    is located and its RANK among all trials out-of-sample (OOS) is
    recorded as a logit. PBO = share of logits <= 0, i.e. how often the
    IS winner is a below-median OOS performer.

    Also returns the OOS-vs-IS Sharpe degradation regression and the
    probability that the IS winner loses money OOS.
    """
    if blocks is None:
        blocks = cscv_block_stats(R, n_partitions)
    sums, sumsq, counts = blocks["sums"], blocks["sumsq"], blocks["counts"]
    S, N = sums.shape
    per = per_year or blocks.get("per_year") or periods_per_year()

    def sharpe_of(blk):
        n = counts[list(blk)].sum()
        s = sums[list(blk)].sum(axis=0)
        q = sumsq[list(blk)].sum(axis=0)
        mean = s / n
        var = np.maximum(q / n - mean ** 2, 0) * n / max(n - 1, 1)
        sd = np.sqrt(var)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(sd > 0, mean / sd * np.sqrt(per), 0.0)

    all_combos = list(combinations(range(S), S // 2))
    if len(all_combos) > max_combinations:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(all_combos), size=max_combinations, replace=False)
        all_combos = [all_combos[i] for i in pick]

    logits, is_sr, oos_sr = [], [], []
    all_blocks = set(range(S))
    for is_blocks in all_combos:
        oos_blocks = tuple(sorted(all_blocks - set(is_blocks)))
        sr_is = sharpe_of(is_blocks)
        sr_oos = sharpe_of(oos_blocks)
        n_star = int(np.argmax(sr_is))
        rank = (sr_oos < sr_oos[n_star]).sum() + 0.5 * (sr_oos == sr_oos[n_star]).sum() + 0.5
        w = rank / (N + 1)  # relative OOS rank of the IS winner, in (0,1)
        logits.append(np.log(w / (1 - w)))
        is_sr.append(sr_is[n_star])
        oos_sr.append(sr_oos[n_star])

    logits, is_sr, oos_sr = map(np.asarray, (logits, is_sr, oos_sr))
    slope, intercept = np.polyfit(is_sr, oos_sr, 1) if len(is_sr) > 1 and is_sr.std() > 0 else (np.nan, np.nan)
    return dict(
        pbo=float((logits <= 0).mean()),
        logits=logits,
        is_sharpe=is_sr,
        oos_sharpe=oos_sr,
        degradation_slope=float(slope),
        degradation_intercept=float(intercept),
        prob_oos_loss=float((oos_sr < 0).mean()),
        n_trials=N,
        n_combinations=len(all_combos),
    )


# --------------------------------------------------------------------------
# Probabilistic / Deflated Sharpe ratio  (AFML ch. 14, Bailey & LdP 2014)
# --------------------------------------------------------------------------

def _moments(returns) -> tuple[float, float, float, int]:
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    T = len(r)
    sd = r.std(ddof=1) if T > 1 else 0.0
    sr = r.mean() / sd if sd > 0 else 0.0                 # per-period Sharpe
    g3 = float(_skew(r)) if T > 2 else 0.0
    g4 = float(_kurtosis(r, fisher=False)) if T > 3 else 3.0  # non-excess kurtosis
    return float(sr), g3, g4, T


def probabilistic_sharpe_ratio(sr: float, sr_benchmark: float, T: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """PSR = P[true SR > sr_benchmark], with all Sharpes in PER-PERIOD units."""
    denom = np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    z = (sr - sr_benchmark) * np.sqrt(max(T - 1, 1)) / denom
    return float(norm.cdf(z))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """E[max SR] of n_trials i.i.d. trials with Sharpe variance var_sr
    (per-period units), Bailey & Lopez de Prado (2014) eq. (6)."""
    if n_trials <= 1 or not var_sr > 0:     # also catches a NaN variance
        return 0.0
    return float(np.sqrt(var_sr) * (
        (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials) + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * np.e))
    ))


def deflated_sharpe_ratio(returns, n_trials: int, var_sr_trials: float, ppy: int | None = None) -> dict:
    """Deflated Sharpe Ratio of a strategy that was the best of `n_trials`
    attempts whose per-period Sharpes had variance `var_sr_trials`.
    Returns the DSR probability, the deflating benchmark SR* (annualized
    for readability) and the PSR against zero.

    The observations are the stream's sessions on intraday data
    (strategy.observations: session-compounded returns, their count as T,
    their skew and kurtosis), so `var_sr_trials` must be per session there
    (`observations_per_year`). With `ppy` given: the rows as they are."""
    if ppy is None:
        returns, ppy = observations(returns)
    sr, g3, g4, T = _moments(returns)
    sr_star = expected_max_sharpe(n_trials, var_sr_trials)
    return dict(
        sharpe_annual=sr * np.sqrt(ppy),
        sr_star_annual=sr_star * np.sqrt(ppy),
        psr0=probabilistic_sharpe_ratio(sr, 0.0, T, g3, g4),
        dsr=probabilistic_sharpe_ratio(sr, sr_star, T, g3, g4),
        n_trials=n_trials,
        T=T,
        skew=g3,
        kurtosis=g4,
    )


def effective_n_trials(returns_frame: pd.DataFrame, max_clusters: int = 30) -> dict:
    """Effective number of independent trials (Lopez de Prado 2019, "A Data
    Science Solution to the Multiple-Testing Crisis in Financial Research").

    Hundreds of templates are not hundreds of independent bets: a trend
    template with a 20-bar channel and one with a 40-bar channel are
    nearly the same trial. Trials are clustered on the correlation of
    their return streams (hierarchical, average linkage; the number of
    clusters maximizes the silhouette score), each cluster is collapsed
    to its equal-weight average, and the DSR is then computed with
    N = number of clusters and the variance of the CLUSTER Sharpes.
    Returns n_eff, cluster labels and the per-period variance of cluster Sharpes.
    On intraday data the periods are sessions (strategy.session_frame), the
    units `deflated_sharpe_ratio` measures the stream in."""
    from sklearn.metrics import silhouette_score

    X = session_frame(returns_frame.fillna(0.0))
    N = X.shape[1]
    if N < 3:
        sr = X.apply(lambda c: c.mean() / c.std(ddof=1) if c.std(ddof=1) > 0 else 0.0)
        return dict(n_eff=N, labels=np.arange(N), var_sr_period=float(sr.var()) if N > 1 else 0.0)
    corr = X.corr().fillna(0.0).clip(-1, 1)
    dist = np.sqrt(0.5 * (1 - corr)).to_numpy().copy()
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="average")
    from scipy.cluster.hierarchy import fcluster
    best_k, best_s, best_labels = 1, -1.0, np.zeros(N, dtype=int)
    for k in range(2, min(max_clusters, N - 1) + 1):
        labels = fcluster(link, t=k, criterion="maxclust")
        if len(np.unique(labels)) < 2:
            continue
        s = silhouette_score(dist, labels, metric="precomputed")
        if s > best_s:
            best_k, best_s, best_labels = len(np.unique(labels)), s, labels
    cluster_rets = pd.DataFrame({c: X.loc[:, best_labels == c].mean(axis=1) for c in np.unique(best_labels)})
    sr = cluster_rets.apply(lambda c: c.mean() / c.std(ddof=1) if c.std(ddof=1) > 0 else 0.0)
    return dict(n_eff=int(best_k), labels=best_labels, var_sr_period=float(sr.var()) if best_k > 1 else 0.0,
                silhouette=float(best_s))


def min_backtest_length(n_trials: int, target_sharpe_annual: float, ppy: int | None = None) -> float:
    """Minimum Backtest Length (Bailey et al. 2014, AFML 11.5): number of
    YEARS of track record needed so that a Sharpe of `target_sharpe_annual`
    could not be expected from the best of `n_trials` pure-noise trials.
    Uses the closed-form upper bound MinBTL ~ 2 ln N / SR^2 (per period)."""
    if target_sharpe_annual <= 0 or n_trials < 2:
        return np.inf
    ppy = periods_per_year() if ppy is None else ppy
    sr = target_sharpe_annual / np.sqrt(ppy)
    periods = 2 * np.log(n_trials) / sr ** 2
    return float(periods / ppy)


# --------------------------------------------------------------------------
# stationary bootstrap Monte Carlo  (Politis & Romano 1994)
# --------------------------------------------------------------------------

def stationary_bootstrap_indices(T: int, n_boot: int, mean_block: float, rng) -> np.ndarray:
    p = 1.0 / max(mean_block, 1.0)
    out = np.empty((n_boot, T), dtype=np.int64)
    for b in range(n_boot):
        lens = rng.geometric(p, size=int(T * p * 2) + 10)
        while lens.sum() < T:
            lens = np.concatenate([lens, rng.geometric(p, size=int(T * p) + 10)])
        starts = rng.integers(0, T, size=len(lens))
        total = int(lens.sum())
        offsets = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
        out[b] = ((np.repeat(starts, lens) + offsets) % T)[:T]
    return out


def bootstrap_sharpe_pvalue(returns, n_boot: int = 2000, mean_block: float = 20.0, seed: int = 0) -> dict:
    """Monte Carlo p-value of H0 'this strategy has zero expected return'.
    The observed returns are demeaned, resampled with a stationary block
    bootstrap (keeps autocorrelation and volatility clustering), and the
    Sharpe of each resample compared with the observed one.
    financial-hacker's rule of thumb: p < 5 % good, p > 15 % don't trust it.

    On intraday data the observations are the stream's session returns
    (strategy.observations), so the blocks are `mean_block` SESSIONS long and
    the dependence inside a day is kept whole."""
    r, per = observations(returns)
    r = r[~np.isnan(r)]
    T = len(r)
    if T < 20 or r.std() == 0:
        return dict(sharpe=0.0, p_value=1.0, n_boot=0)
    rng = np.random.default_rng(seed)
    obs = r.mean() / r.std(ddof=1)
    r0 = r - r.mean()
    idx = stationary_bootstrap_indices(T, n_boot, mean_block, rng)
    samples = r0[idx]
    sd = samples.std(axis=1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = np.where(sd > 0, samples.mean(axis=1) / sd, 0.0)
    p = float((boot >= obs).mean())
    return dict(sharpe=float(obs * np.sqrt(per)), p_value=p, n_boot=n_boot)


def bootstrap_sharpe_difference(a: pd.Series, b: pd.Series, n_boot: int = 2000, mean_block: float = 20.0,
                                seed: int = 0, ci: float = 0.90) -> dict:
    """Annualized Sharpe of `a` minus that of `b`, with a `ci` percentile
    interval from a stationary block bootstrap of the PAIRED observations
    (one set of resampled indices for both streams, so their correlation is
    kept: two near-identical curves get a narrow interval around a small gap).

    The two streams must cover the same bars. As for `bootstrap_sharpe_pvalue`
    the observations are session returns on intraday data, so `mean_block`
    counts observations (sessions there, bars on daily data). The point
    estimate equals annualized_sharpe(a) - annualized_sharpe(b)."""
    if not a.index.equals(b.index):
        raise ValueError("bootstrap_sharpe_difference: the two streams must cover the same bars")
    ra, per = observations(a)
    rb, _ = observations(b)
    ra, rb = np.asarray(ra, dtype=float), np.asarray(rb, dtype=float)

    def sharpe_rows(x):
        sd = x.std(axis=-1, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(sd > 0, x.mean(axis=-1) / sd, 0.0) * np.sqrt(per)

    T = len(ra)
    if T < 3:
        return dict(diff=0.0, lo=0.0, hi=0.0, ci=ci, n_boot=0, mean_block=float(mean_block), n_obs=T)
    diff = float(sharpe_rows(ra) - sharpe_rows(rb))
    if n_boot < 1:
        # no resamples (--n-boot 0): the gap is measured, its interval is not
        return dict(diff=diff, lo=np.nan, hi=np.nan, ci=ci, n_boot=0, mean_block=float(mean_block), n_obs=T)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(T, n_boot, mean_block, rng)
    boot = sharpe_rows(ra[idx]) - sharpe_rows(rb[idx])
    lo, hi = np.quantile(boot, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return dict(diff=diff, lo=float(lo), hi=float(hi), ci=ci, n_boot=int(n_boot),
                mean_block=float(mean_block), n_obs=T)


def reality_check(returns_frame: pd.DataFrame, n_boot: int = 2000, mean_block: float = 20.0, seed: int = 0) -> dict:
    """White's (2000) Reality Check for data snooping across a FAMILY.
    H0: no strategy in the family beats a zero-return benchmark. The
    statistic is the best mean return in the family; its null
    distribution is obtained by bootstrapping the demeaned family jointly
    (same resampled dates for every strategy, so cross-correlation is kept).
    On intraday data the rows are sessions (strategy.session_frame)."""
    X = session_frame(returns_frame.fillna(0.0)).to_numpy(dtype=float)
    T, K = X.shape
    if T < 20 or K == 0:
        return dict(best=None, statistic=0.0, p_value=1.0)
    rng = np.random.default_rng(seed)
    fbar = X.mean(axis=0)
    V = np.sqrt(T) * fbar.max()
    idx = stationary_bootstrap_indices(T, n_boot, mean_block, rng)
    Vb = np.empty(n_boot)
    for b in range(n_boot):
        Vb[b] = np.sqrt(T) * (X[idx[b]].mean(axis=0) - fbar).max()
    return dict(
        best=returns_frame.columns[int(fbar.argmax())],
        statistic=float(V),
        p_value=float((Vb >= V).mean()),
        n_boot=n_boot,
    )


# --------------------------------------------------------------------------
# Hierarchical Risk Parity  (AFML ch. 16)
# --------------------------------------------------------------------------

def hrp_weights(returns_frame: pd.DataFrame) -> pd.Series:
    cols = list(returns_frame.columns)
    if len(cols) == 1:
        return pd.Series([1.0], index=cols)

    # A column with zero (or non-finite) variance is a strategy that never
    # traded. Inverse-variance weighting would divide by zero for it, and the
    # resulting NaN cluster variance silently degrades the bisection to a 50/50
    # split -- handing a dead strategy a large share of the book. Give those
    # columns no weight and run HRP on the rest.
    var = returns_frame.var()
    live = [c for c in cols if np.isfinite(var[c]) and var[c] > 0]
    if len(live) < len(cols):
        if not live:
            return pd.Series(1.0 / len(cols), index=cols)
        w = hrp_weights(returns_frame[live]) if len(live) > 1 else pd.Series([1.0], index=live)
        return w.reindex(cols).fillna(0.0)

    cov = returns_frame.cov()
    corr = returns_frame.corr().fillna(0.0)
    dist = np.sqrt(0.5 * (1 - corr.clip(-1, 1))).to_numpy().copy()
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    order = [cols[i] for i in leaves_list(link)]

    def inv_var_w(items):
        ivp = 1.0 / np.diag(cov.loc[items, items].values)
        ivp /= ivp.sum()
        return ivp

    def cluster_var(items):
        w = inv_var_w(items)
        return float(w @ cov.loc[items, items].values @ w)

    w = pd.Series(1.0, index=order)
    clusters = [order]
    while clusters:
        clusters = [c[j:k] for c in clusters if len(c) > 1
                    for j, k in ((0, len(c) // 2), (len(c) // 2, len(c)))]
        for i in range(0, len(clusters), 2):
            left, right = clusters[i], clusters[i + 1]
            vl, vr = cluster_var(left), cluster_var(right)
            alpha = 1 - vl / (vl + vr) if (vl + vr) > 0 else 0.5
            w[left] *= alpha
            w[right] *= 1 - alpha
    return w.reindex(cols)
