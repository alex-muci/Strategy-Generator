"""
portfolio.py
------------
Ranger's "portfolio concept": don't pick the single best strategy,
build a family whose return streams don't all rise and fall together.

Given many templates' out-of-sample (walk-forward) return streams,
this module:
  1. filters out weak/overfit-looking candidates (min OOS Sharpe, min
     windows, optionally Pardo's WFA criteria)
  2. computes the correlation matrix of their daily OOS returns
  3. picks a subset either greedily (best Sharpe first, add only
     candidates below a correlation ceiling while the portfolio Sharpe
     improves) or by hierarchical clustering (best member of each
     correlation cluster)
  4. weights it equally or with Hierarchical Risk Parity (AFML ch. 16)

The catch -- and the reason for `walk_forward_portfolio` -- is that
step 1-3 look at the WHOLE out-of-sample history. Selecting the best of
hundreds of "OOS" curves makes the resulting portfolio curve in-sample
again. The nested walk-forward re-runs the selection -- the same
candidate filter, recomputed from the walk-forward windows that had
ended by then -- at every window boundary using only the OOS history
available up to then and applies it to the next window: a "doubly
out-of-sample" curve, which is the honest number to quote.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from strategy import annualized_sharpe, compound
from robustness import hrp_weights
from walkforward import summarize_walk_forward

# the static filter's evidence thresholds, shared with the nested selection
# (pipeline.build_portfolios passes them to both)
MIN_TRADES = 10
MIN_WINDOWS = 3
# the OOS history a nested re-selection needs before it picks anything
MIN_HIST_BARS = 60


def returns_frame(wfa_results: dict) -> pd.DataFrame:
    """{name: walk_forward() output} -> DataFrame of per-bar OOS returns,
    one column per template, on the dates every template has covered."""
    series = {name: res["oos_returns"] for name, res in wfa_results.items() if len(res["oos_returns"]) > 2}
    if not series:
        return pd.DataFrame()
    return pd.concat(series, axis=1, join="inner").fillna(0.0)


def candidate_table(wfa_results: dict, rets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, res in wfa_results.items():
        s = res["summary"]
        rows.append(dict(
            template=name,
            oos_sharpe=annualized_sharpe(rets[name]) if name in rets.columns else 0.0,
            oos_cagr=s["oos_cagr"], oos_max_dd=s["oos_max_drawdown"],
            wfe=s["wfe"], pct_profitable_windows=s["pct_profitable_windows"],
            n_windows=s["n_windows"],
            # windows the optimizer found a tradeable fit in; `n_windows` is the
            # same for every template on the same bars, so it filters nothing
            n_live_windows=s.get("n_live_windows", s["n_windows"]),
            n_trades_oos=s["n_trades_oos"],
            param_change_rate=s["param_change_rate"], pardo_pass=s["pardo_pass"],
            oos_exposure=s.get("oos_exposure", np.nan),
            oos_notional=s.get("oos_notional", np.nan),
            oos_avg_net_exposure=s.get("oos_avg_net_exposure", np.nan),
        ))
    return pd.DataFrame(rows).set_index("template")


def _qualifying(table: pd.DataFrame, min_sharpe, min_windows, require_pardo, min_wfe, min_trades,
                available=None):
    q = ((table["oos_sharpe"] >= min_sharpe) & (table["n_live_windows"] >= min_windows)
         & (table["n_trades_oos"] >= min_trades)
         # an account that went to zero or below was closed: its Sharpe, diluted
         # by the flat bars after it, does not make it a candidate
         & (table["oos_max_dd"].fillna(0.0) > -1.0))
    if require_pardo:
        q &= table["pardo_pass"]
    if min_wfe is not None:
        q &= table["wfe"].fillna(-np.inf) >= min_wfe
    if available is not None:
        # a template whose walk-forward produced no usable OOS series has no
        # column in the aligned returns frame; it is scored 0.0 in `table`, so
        # with min_sharpe <= 0 it would otherwise qualify and then KeyError.
        q &= table.index.isin(available)
    return list(table.index[q])


def select_subset(rets: pd.DataFrame, candidates: list, method: str = "greedy",
                  max_strategies: int = 8, corr_ceiling: float = 0.6) -> list:
    """Pick a diversified subset of `candidates` (columns of `rets`)."""
    if not candidates:
        return []
    sharpes = {c: annualized_sharpe(rets[c]) for c in candidates}
    ranked = sorted(candidates, key=lambda c: sharpes[c], reverse=True)
    if len(candidates) == 1:
        return ranked

    if method == "cluster":
        corr = rets[candidates].corr().fillna(0.0)
        dist = np.sqrt(0.5 * (1 - corr.clip(-1, 1))).to_numpy().copy()
        np.fill_diagonal(dist, 0.0)
        link = linkage(squareform(dist, checks=False), method="average")
        labels = fcluster(link, t=min(max_strategies, len(candidates)), criterion="maxclust")
        chosen = {}
        for name, lab in zip(candidates, labels):
            if lab not in chosen or sharpes[name] > sharpes[chosen[lab]]:
                chosen[lab] = name
        return sorted(chosen.values(), key=lambda c: sharpes[c], reverse=True)

    # greedy: start with the best, add while the equal-weight Sharpe improves
    corr = rets[candidates].corr()
    selected = [ranked[0]]
    for _ in range(max_strategies - 1):
        current = annualized_sharpe(rets[selected].mean(axis=1))
        best_c, best_s = None, current
        for name in ranked:
            if name in selected:
                continue
            # a flat (zero-variance) stream has undefined correlation: treat it as
            # failing the ceiling rather than as conveniently uncorrelated
            if any(not (abs(corr.loc[name, s]) <= corr_ceiling) for s in selected):
                continue
            sh = annualized_sharpe(rets[selected + [name]].mean(axis=1))
            if sh > best_s:
                best_s, best_c = sh, name
        if best_c is None:
            break
        selected.append(best_c)
    return selected


def portfolio_weights(rets: pd.DataFrame, weighting: str = "equal") -> pd.Series:
    if rets.shape[1] == 0:
        return pd.Series(dtype=float)
    if weighting == "hrp":
        w = hrp_weights(rets)
        return w / w.sum()
    return pd.Series(1.0 / rets.shape[1], index=rets.columns)


def close_after_ruin(r: pd.Series) -> pd.Series:
    """Portfolio returns with every bar after the compounded curve first
    reaches zero or below set to 0: that account is closed (strategy.compound
    freezes its curve), so the other slots' later returns are not its returns
    and must not enter its Sharpe either."""
    if not len(r):
        return r
    eq = compound(r.to_numpy())
    dead = np.flatnonzero(eq <= 0.0)
    if not len(dead):
        return r
    out = r.copy()
    out.iloc[dead[0] + 1:] = 0.0
    return out


def select_portfolio(
    wfa_results: dict,
    min_sharpe: float = 0.2,
    min_windows: int = MIN_WINDOWS,
    min_trades: int = MIN_TRADES,
    max_strategies: int = 8,
    corr_ceiling: float = 0.6,
    require_pardo: bool = False,
    min_wfe: float | None = None,
    method: str = "greedy",
    weighting: str = "equal",
    initial_equity: float = 100_000.0,
) -> dict:
    """Static (full-history) portfolio selection. Returns dict with:
      selected, weights, corr_matrix, portfolio_returns, portfolio_equity,
      candidate_stats (DataFrame, one row per template), qualifying (list)
    """
    rets = returns_frame(wfa_results)
    table = candidate_table(wfa_results, rets)
    qualifying = _qualifying(table, min_sharpe, min_windows, require_pardo, min_wfe, min_trades,
                             available=set(rets.columns))
    selected = select_subset(rets, qualifying, method, max_strategies, corr_ceiling)

    if not selected:
        return dict(selected=[], weights=pd.Series(dtype=float), corr_matrix=pd.DataFrame(),
                    portfolio_returns=pd.Series(dtype=float), portfolio_equity=pd.Series(dtype=float),
                    candidate_stats=table, qualifying=qualifying)

    weights = portfolio_weights(rets[selected], weighting)
    port_rets = close_after_ruin((rets[selected] * weights).sum(axis=1))
    return dict(
        selected=selected,
        weights=weights,
        corr_matrix=rets[qualifying].corr(),
        portfolio_returns=port_rets,
        portfolio_equity=pd.Series(initial_equity * compound(port_rets.to_numpy()), index=port_rets.index),
        candidate_stats=table,
        qualifying=qualifying,
    )


def trade_count_proxy(rets: pd.DataFrame) -> pd.Series:
    """Trades per column estimated from returns alone: the number of runs of
    non-zero returns. A strategy that is flat earns exactly 0 on the bar, so
    each holding period shows up as one run (a held bar on which the price
    did not move splits a run, and back-to-back trades merge: an estimate)."""
    active = rets.fillna(0.0).ne(0.0)
    return (active & ~active.shift(1, fill_value=False)).sum()


def _ruined(r: pd.Series) -> bool:
    """Whether the account behind a return stream went to zero or below."""
    return bool(len(r)) and bool(compound(r.to_numpy()).min() <= 0.0)


def _causal_filter(cands: list, hist: pd.DataFrame, windows: dict, start, min_trades: int,
                   min_windows: int, require_pardo: bool, min_wfe, *,
                   hist_start=None, full_hist: pd.DataFrame | None = None) -> list:
    """The static filter (trades, live windows, Pardo, WFE) with every number
    recomputed from the walk-forward windows whose OOS period ENDED before
    `start`, and the OOS returns `hist` up to then.

    `hist_start` (a rolling lookback, see walk_forward_portfolio): only the
    windows whose OOS period lies entirely inside the lookback -- it STARTED
    at or after `hist_start` -- count, so the trade, window and WFE evidence
    describes the same bars as the returns in `hist`. A window half outside
    would contribute trades that are not in `hist`. A ruin is an account
    state, not evidence: it is read off `full_hist` (all the OOS history so
    far), so an account closed before the lookback stays closed."""
    keep = []
    for c in cands:
        past = [w for w in windows.get(c, []) if w.get("test_end") is not None and w["test_end"] < start
                and (hist_start is None or w["test_start"] >= hist_start)]
        s = summarize_walk_forward(past, hist[c])
        if s["n_trades_oos"] < min_trades or s["n_live_windows"] < min_windows:
            continue
        if hist_start is None:
            if s["oos_max_drawdown"] <= -1.0:      # ruined so far: a closed account (see _qualifying)
                continue
        elif _ruined((hist if full_hist is None else full_hist)[c]):
            continue
        if require_pardo and not s["pardo_pass"]:
            continue
        if min_wfe is not None and not (np.isfinite(s["wfe"]) and s["wfe"] >= min_wfe):
            continue
        keep.append(c)
    return keep


def walk_forward_portfolio(
    rets: pd.DataFrame,
    boundaries: list,
    min_history_windows: int = 4,
    min_sharpe: float = 0.2,
    min_trades_proxy: int = 0,
    max_strategies: int = 8,
    corr_ceiling: float = 0.6,
    method: str = "greedy",
    weighting: str = "equal",
    initial_equity: float = 100_000.0,
    *,
    windows: dict | None = None,
    min_trades: int = 0,
    min_windows: int = 0,
    require_pardo: bool = False,
    min_wfe: float | None = None,
    lookback_bars: int | None = None,
) -> dict:
    """Nested walk-forward of the PORTFOLIO SELECTION itself.

    At each test-window boundary (after `min_history_windows` windows of
    OOS history exist) the candidate filter, subset selection and weights
    are recomputed from the OOS returns realised SO FAR, then held over
    the next window. Nothing about the future enters the choice, so the
    resulting curve is out-of-sample with respect to both the parameter
    optimization and the template selection.

    The candidate filter:
      min_sharpe        OOS Sharpe of the history so far
      min_trades_proxy  trades so far as estimated from the returns alone
                        (`trade_count_proxy`: runs of non-zero returns); for
                        callers that have no walk-forward windows
      windows           {name: walk_forward()["windows"]}; when given, the
                        static filter's evidence is recomputed from the
                        windows whose OOS period ended before the block:
                        `min_trades` OOS trades and `min_windows` live windows
                        SO FAR, and optionally Pardo's criteria / a min WFE
                        (see select_portfolio). Counts accumulate, so early
                        blocks face a stricter bar than the full-history filter.

    The lookback:
      lookback_bars     None (default): every re-selection sees ALL the OOS
                        history so far (an expanding lookback, the headline).
                        An int L: only its last L bars -- the Sharpe filter,
                        the subset selection and the weights use those bars,
                        and the window evidence only the windows whose OOS
                        period lies entirely inside them (`_causal_filter`).
                        A robustness check of how much the result depends on
                        old history; everything else is the same. While the
                        history so far is at most L bars the two coincide.
                        At least MIN_HIST_BARS, so that both lookbacks skip
                        the same (too short) boundaries and cover the same bars.

    Each `selections` entry records the period start, what was selected with
    which weights, and the history the choice saw (`hist_start`, `n_hist_bars`).
    """
    if lookback_bars is not None:
        if isinstance(lookback_bars, bool) or int(lookback_bars) != lookback_bars or lookback_bars < MIN_HIST_BARS:
            raise ValueError(f"lookback_bars must be None or an integer >= {MIN_HIST_BARS}, not {lookback_bars!r}")
        lookback_bars = int(lookback_bars)
    boundaries = sorted(set(boundaries))
    parts, log = [], []
    for j in range(min_history_windows, len(boundaries)):
        start = boundaries[j]
        end = boundaries[j + 1] if j + 1 < len(boundaries) else None
        full = rets.loc[: start - pd.Timedelta(nanoseconds=1)]
        hist = full if lookback_bars is None else full.iloc[-lookback_bars:]
        if len(hist) < MIN_HIST_BARS:
            continue
        seen = dict(period_start=start, hist_start=hist.index[0], n_hist_bars=int(len(hist)))
        block = rets.loc[start:end] if end is None else rets.loc[start: end - pd.Timedelta(nanoseconds=1)]
        if parts and compound(pd.concat(parts).to_numpy())[-1] <= 0.0:
            # the book went to zero or below in an earlier period: it is closed
            # (close_after_ruin), nothing is selected again
            parts.append(pd.Series(0.0, index=block.index))
            log.append(dict(seen, selected=[], weights={}, ruined=True))
            continue
        sharpes = hist.apply(annualized_sharpe)
        ok = sharpes >= min_sharpe
        if min_trades_proxy > 0:
            ok &= trade_count_proxy(hist) >= min_trades_proxy
        cands = list(sharpes.index[ok])
        if windows is not None:
            rolling = dict(hist_start=hist.index[0], full_hist=full) if lookback_bars is not None else {}
            cands = _causal_filter(cands, hist, windows, start, min_trades, min_windows, require_pardo, min_wfe,
                                   **rolling)
        sel = select_subset(hist, cands, method, max_strategies, corr_ceiling)
        if not sel or block.empty:
            parts.append(pd.Series(0.0, index=block.index))
            log.append(dict(seen, selected=[], weights={}))
            continue
        w = portfolio_weights(hist[sel], weighting)
        parts.append((block[sel] * w).sum(axis=1))
        # the weights as applied (unrounded): a replay of the period must reproduce
        # the block's return to the last digit, not to three
        log.append(dict(seen, selected=sel, weights=w.to_dict()))

    port = close_after_ruin(pd.concat(parts)) if parts else pd.Series(dtype=float)
    return dict(
        portfolio_returns=port,
        portfolio_equity=(pd.Series(initial_equity * compound(port.to_numpy()), index=port.index)
                          if len(port) else pd.Series(dtype=float)),
        selections=log,
        sharpe=annualized_sharpe(port) if len(port) > 2 else 0.0,
        lookback_bars=lookback_bars,
    )


# --------------------------------------------------------------------------
# comparing two selection logs (the rolling-lookback robustness check)
# --------------------------------------------------------------------------

def selection_turnover(prev: dict, new: dict) -> float:
    """Half the L1 distance between two books' weights {name: weight}, cash
    included as a leg of its own (1 - the sum of the weights): 0 = the same
    book, 1 = a full replacement. Cash -> book and book -> cash are 1, cash ->
    cash is 0."""
    names = set(prev) | set(new)
    moved = sum(abs(float(new.get(n, 0.0)) - float(prev.get(n, 0.0))) for n in names)
    cash = abs((1.0 - sum(map(float, new.values()))) - (1.0 - sum(map(float, prev.values()))))
    return 0.5 * (moved + cash)


def turnover_per_reselection(selections: list) -> list:
    """`selection_turnover` from each period's book to the next one's: one
    number per re-selection after the first (the first build is not a change)."""
    sels = sorted(selections, key=lambda s: s["period_start"])
    return [selection_turnover(a["weights"], b["weights"]) for a, b in zip(sels, sels[1:])]


def selection_overlap(a, b) -> float:
    """Jaccard overlap |A & B| / |A | B| of two selected sets; 1 when both are cash."""
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
