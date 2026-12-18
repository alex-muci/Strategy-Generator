"""AdaHedge over multi-horizon trend experts (docs/hedge_macd_study.md).

Question: does the hedge learner work on the real series in data_dump/ when
its experts are trend indicators that span short, medium and long horizons
(MACD-style EWMAC, time-series momentum, moving-average crosses) instead of
the channel-break ladders?

Experts (all on the follow side, stance in [-1, 1] at the close of bar t):
  * EWMAC f/s for (2,8) (4,16) (8,32) (16,64) (32,128) (64,256): the
    difference of two EMAs (truncated, renormalised FIR weights, so every bar
    is an exact function of a fixed window) over sigma, the std of 60 close
    differences; scaled by Carver's forecast scalars to an average |forecast|
    of 10, capped at 20, and divided by 20.
  * TSMOM n for n in 21, 63, 126, 252: the sign of the n-bar price change.
  * MA cross 20/100 and 50/200: the sign of SMA(fast) - SMA(slow).

Learner: the repo's own (strategy._stance_loss, strategy._adahedge_loop):
the same loss and update the hedge ladders use. Committee position at the
close of t = sum_e W[t, e] * S[t, e].

P&L for every strategy, so they are compared on the same footing: the
position decided at the close of t is filled at the open of t+1 and held to
the open of t+2, vol-targeted to 15 % a year (60-bar realised vol at t),
5 bp a side on the notional traded. Scored from bar 900 (2019-08) on, once every
expert is formed.

    python extra_utils/hedge_study/macd_experts.py            # real data + planted, ~4 min
    python extra_utils/hedge_study/macd_experts.py --quick    # real data only
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
import strategy as S  # noqa: E402
from robustness import stationary_bootstrap_indices  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
ASSETS = ("spy", "tlt", "gld", "uso")
EVAL = 900   # scoring starts once every expert is formed (EWMAC 64/256's truncated EMA has 886 taps)
COST_BPS = 5.0
EWMAC = [(2, 8, 10.6), (4, 16, 7.5), (8, 32, 5.3), (16, 64, 3.75), (32, 128, 2.65), (64, 256, 1.87)]
TSMOM = [21, 63, 126, 252]
MAX = [(20, 100), (50, 200)]
GROUPS = {"short": ["ewmac2_8", "ewmac4_16", "ewmac8_32", "tsmom21"],
          "medium": ["ewmac16_64", "ewmac32_128", "tsmom63", "ma20_100"],
          "long": ["ewmac64_256", "tsmom126", "tsmom252", "ma50_200"]}
FAST = (250, S.HEDGE_HORIZONS)
SLOW = (750, S.HEDGE_SLOW_HORIZONS)


def sharpe(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 0 else 0.0


def load(asset):
    return pd.read_csv(os.path.join(ROOT, "data_dump", f"{asset}.csv"), index_col=0, parse_dates=True)


def _ema_weights(span, tol=1e-3):
    a = 2.0 / (span + 1.0)
    k = int(np.ceil(np.log(tol) / np.log(1.0 - a)))
    w = a * (1.0 - a) ** np.arange(k + 1)
    return w / w.sum()


def _fir(c, w):
    out = np.full(len(c), np.nan)
    v = np.convolve(c, w, mode="full")[:len(c)]     # v[t] = sum_k w[k] c[t-k]: bars <= t only
    out[len(w) - 1:] = v[len(w) - 1:]
    return out


def experts(df):
    """(S, formed, names): T x 12 stances, the mask of bars they are formed on."""
    c = df["Close"].to_numpy(float)
    sig = S._fc_sigma_fast(c, 60)
    cols, names = [], []
    for f, sl, scalar in EWMAC:
        raw = _fir(c, _ema_weights(f)) - _fir(c, _ema_weights(sl))
        cols.append(np.clip(scalar * raw / sig, -20.0, 20.0) / 20.0)
        names.append(f"ewmac{f}_{sl}")
    for n in TSMOM:
        x = np.full(len(c), np.nan)
        x[n:] = np.sign(c[n:] - c[:-n])
        cols.append(x)
        names.append(f"tsmom{n}")
    for f, sl in MAX:
        cs = pd.Series(c)
        cols.append(np.sign((cs.rolling(f).mean() - cs.rolling(sl).mean()).to_numpy()))
        names.append(f"ma{f}_{sl}")
    X = np.column_stack(cols)
    formed = ~np.isnan(X)
    return np.nan_to_num(X), formed, names


def group_stances(X, names):
    idx = {n: i for i, n in enumerate(names)}
    G = np.column_stack([X[:, [idx[n] for n in v]].mean(axis=1) for v in GROUPS.values()])
    return G, list(GROUPS)


def pnl(df, p, cost_bps=COST_BPS, target=0.15):
    o = df["Open"].to_numpy(float)
    c = df["Close"].to_numpy(float)
    r = np.zeros(len(o))
    r[:-2] = o[2:] / o[1:-1] - 1.0
    vol = (pd.Series(c).pct_change().rolling(60).std() * np.sqrt(252)).to_numpy()
    notional = np.nan_to_num(np.nan_to_num(p) * np.where(vol > 0, target / vol, 0.0))
    tc = np.abs(np.diff(np.r_[0.0, notional])) * cost_bps / 1e4
    return pd.Series(notional * r - tc, index=df.index)


def learn(df, X, formed, memory, horizons, share="fixed_share", cost_bps=COST_BPS, loss=None):
    """Committee position and weights of the hedge learner over the experts X."""
    if loss is None:
        loss = S._stance_loss(df, 20, X, formed, cost_bps)
    W = S._adahedge_loop(loss, memory, horizons, share=share)[0]
    return (W * X).sum(axis=1), W


def table(rows):
    t = pd.DataFrame(rows)
    t["avg"] = t.mean(axis=1)
    try:
        return t.round(2).to_markdown()
    except ImportError:                 # to_markdown needs tabulate
        return t.round(2).to_string()


def real_data():
    data = {a: load(a) for a in ASSETS}
    built = {a: experts(data[a]) for a in ASSETS}
    rows, halves, series = {}, {}, {}
    # the pooled learner: one set of weights from the four assets' mean loss
    groups = {a: group_stances(built[a][0], built[a][2])[0] for a in ASSETS}
    gform = {}
    for a in ASSETS:
        X, F, names = built[a]
        col = {n: i for i, n in enumerate(names)}
        # a group is formed once every member is
        gform[a] = np.column_stack([F[:, [col[n] for n in v]].all(axis=1) for v in GROUPS.values()])
    same_index = all(data[a].index.equals(data["spy"].index) for a in ASSETS)
    pooled = None
    if same_index:
        pooled = np.mean([S._stance_loss(data[a], 20, groups[a], gform[a], COST_BPS) for a in ASSETS], axis=0)
    for a in ASSETS:
        df = data[a]
        X, F, names = built[a]
        G = groups[a]
        res = {"buy and hold": pnl(df, np.ones(len(df)))}
        for j, n in enumerate(names):
            res[n] = pnl(df, X[:, j])
        res["EQUAL weight, 12 experts"] = pnl(df, X.mean(axis=1))
        for gi, gname in enumerate(GROUPS):
            res[f"group {gname} (equal inside)"] = pnl(df, G[:, gi])
        for share in ("fixed_share", "discount"):
            for tag, (mem, hz) in (("250", FAST), ("750", SLOW)):
                res[f"hedge 12, {share}, memory {tag}"] = pnl(df, learn(df, X, F, mem, hz, share)[0])
        XX = np.column_stack([X, -X])
        FF = np.column_stack([F, F])
        res["hedge 12 + fades (learned), fixed_share, 750"] = pnl(df, learn(df, XX, FF, *SLOW)[0])
        res["hedge 3 groups, fixed_share, 750"] = pnl(df, learn(df, G, gform[a], *SLOW)[0])
        if pooled is not None:
            res["hedge 3 groups pooled over 4 ETFs, 750"] = pnl(df, learn(df, G, gform[a], *SLOW, loss=pooled)[0])
        rows[a.upper()] = {k: sharpe(v.iloc[EVAL:]) for k, v in res.items()}
        mid = EVAL + (len(df) - EVAL) // 2
        for k in ("buy and hold", "EQUAL weight, 12 experts", "hedge 12, fixed_share, memory 750",
                  "hedge 3 groups, fixed_share, 750"):
            halves.setdefault(k, {})[a.upper() + " 1st"] = sharpe(res[k].iloc[EVAL:mid])
            halves[k][a.upper() + " 2nd"] = sharpe(res[k].iloc[mid:])
        series[a] = res
    print(f"## Out-of-sample Sharpe from bar {EVAL} ({data['spy'].index[EVAL].date()} on)\n")
    print(table(rows))
    print("\n## Halves\n")
    print(pd.DataFrame(halves).T.round(2).to_string())
    # does an expert's rank persist from one year to the next?
    print("\n## Year-on-year Spearman correlation of the 12 experts' Sharpe ranks\n")
    for a in ASSETS:
        P = pd.DataFrame({n: series[a][n] for n in built[a][2]})
        P = P.iloc[EVAL:]
        yr = P.groupby(P.index.year).apply(lambda g: g.apply(sharpe)).iloc[1:-1]   # whole scored years only
        cs = [yr.iloc[i].rank().corr(yr.iloc[i + 1].rank()) for i in range(len(yr) - 1)]
        print(f"{a.upper()}: {np.round(cs, 2).tolist()}  mean {np.mean(cs):.2f}")
    # an equal-risk book of the four ETFs: hedge minus equal weight, block bootstrap
    key = "hedge 12, fixed_share, memory 750"
    H = np.mean([series[a][key].iloc[EVAL:].to_numpy() / series[a][key].iloc[EVAL:].std() for a in ASSETS], axis=0)
    Q = np.mean([series[a]["EQUAL weight, 12 experts"].iloc[EVAL:].to_numpy()
                 / series[a]["EQUAL weight, 12 experts"].iloc[EVAL:].std() for a in ASSETS], axis=0)
    idx = stationary_bootstrap_indices(len(H), 2000, 20, np.random.default_rng(0))
    bs = np.array([sharpe(H[i]) - sharpe(Q[i]) for i in idx])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"\n## Four-ETF equal-risk book\n\nhedge {sharpe(H):.2f}, equal weight {sharpe(Q):.2f}, "
          f"difference {sharpe(H) - sharpe(Q):.2f}, 95 % CI [{lo:.2f}, {hi:.2f}], share of draws above 0 {(bs > 0).mean():.2f}")


def planted_series(T, seed, half_life, snr=0.12, vol=0.01):
    """Returns with a hidden AR(1) drift of the given half-life (a function of
    the bar): r_t = snr * vol * mu_t + noise, mu unit variance."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, 1.0, T)
    mu = np.zeros(T)
    for t in range(1, T):
        phi = 1.0 - 1.0 / half_life(t)
        mu[t] = phi * mu[t - 1] + np.sqrt(1.0 - phi * phi) * e[t]
    r = snr * vol * mu + rng.normal(0.0, vol, T)
    c = 100.0 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.002, "Low": np.minimum(o, c) * 0.998,
                         "Close": c, "Volume": 1.0}, index=pd.bdate_range("1990-01-01", periods=T))


def planted(seeds=6, T=2700):
    cases = {"slow drift (H 250)": lambda t: 250, "fast drift (H 15)": lambda t: 15,
             "switches every 750 bars": lambda t: 15 if (t // 750) % 2 == 0 else 250}
    print(f"\n## Planted drift, {T} bars, {seeds} seeds, no costs (mean Sharpe from bar {EVAL})\n")
    print("| case | equal weight | hedge, fixed_share 750 | best expert in hindsight |\n|---|---|---|---|")
    for name, hl in cases.items():
        out = []
        for seed in range(seeds):
            df = planted_series(T, seed, hl)
            X, F, _ = experts(df)
            q = sharpe(pnl(df, X.mean(axis=1), 0).iloc[EVAL:])
            h = sharpe(pnl(df, learn(df, X, F, *SLOW, cost_bps=0.0)[0], 0).iloc[EVAL:])
            b = max(sharpe(pnl(df, X[:, j], 0).iloc[EVAL:]) for j in range(X.shape[1]))
            out.append((q, h, b))
        q, h, b = np.mean(out, axis=0)
        print(f"| {name} | {q:.2f} | {h:.2f} | {b:.2f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="real data only")
    args = ap.parse_args()
    real_data()
    if not args.quick:
        planted()
