"""Gaussian likelihood of the observables of a linear model, computed exactly from the responses to the shocks.

For a stationary linear model the observables are y_t = sum_j Th[j] e_{t-j} + measurement error. The covariance matrix of the stacked
sample (all quarters, all observables) is the sum over shocks of their autocovariances, plus the measurement-error variances on the
diagonal. The log density of the sample is then evaluated with a Cholesky factorization. This is the exact likelihood of the sample
(the same quantity a Kalman filter returns), not an approximation.

Observables: data/shipped/observables_bcch.csv holds the series whose source is the central bank of Chile (see data/SOURCES.md). The
others are read from user_inputs/observables_user.csv, in the same layout (estimation sample, levels as in the data pipeline). The
transformations that turn the levels into the observables of the model (demeaning on the sample, linear trend for the copper output,
government consumption and partner output, hours split into hours and employment) are those of the estimation.
"""
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular

from common import SHIPPED_DATA, SHIPPED_INE_BCCH, USER_DATA, ROOT, TREND

SAMPLE_END = "2019Q4"


def shock_autocov(Th, N):
    """Autocovariances 0..N-1 of the observables due to each shock: array (shocks, N, k, k)."""
    T, k, ns = Th.shape
    G = np.zeros((ns, N, k, k))
    for s in range(ns):
        P = Th[:, :, s]
        for h in range(min(N, T)):
            G[s, h] = P[h:].T @ P[:T - h]
    return G


def toeplitz(G, H=None):
    """Covariance of the stacked sample (quarter by quarter) from autocovariances (N, k, k); H: measurement-error variances."""
    N, k = G.shape[:2]
    V = np.empty((N, k, N, k))
    for a in range(N):
        for b in range(N):
            V[a, :, b, :] = G[a - b] if a >= b else G[b - a].T
    V = V.reshape(N * k, N * k)
    if H is not None:
        V[np.diag_indices(N * k)] += np.tile(H, N)
    return V


def covariance(solution, N):
    return toeplitz(shock_autocov(solution["Th"], N).sum(0), solution["H"])


def loglik(V, y):
    """Log density of y ~ N(0, V), complete vector."""
    L = cholesky(V, lower=True, check_finite=False)
    z = solve_triangular(L, y, lower=True, check_finite=False)
    return float(-0.5 * (y.size * np.log(2 * np.pi) + z @ z) - np.log(np.diag(L)).sum())


def _line(y, n):
    t = np.arange(len(y), dtype=float)
    return y - np.polyval(np.polyfit(t[:n], y[:n], 1), t)


def _online():
    """Observables downloaded at run time (code/online_data.py): only the columns that could be downloaded are used."""
    try:
        import online_data
        fp = pd.read_csv(SHIPPED_INE_BCCH, index_col=0)["foreign_prices"]
        fp = pd.Series(fp.to_numpy(float), index=pd.PeriodIndex(fp.index, freq="Q"))
        d = online_data.observables_online(fp)
    except Exception as err:                     # no network or no library: the columns are reported as missing
        print(f"run-time downloads not available: {err.__class__.__name__}: {err}", flush=True)
        return []
    d.index = d.index.astype(str)
    d = d.dropna(axis=1, how="all")
    return [d] if not d.empty else []


def _levels():
    """Union of the shipped and the user-supplied levels (user columns are used only where the shipped file has none)."""
    frames = []
    if SHIPPED_DATA.exists():
        frames.append(pd.read_csv(SHIPPED_DATA, index_col=0))
    if SHIPPED_INE_BCCH.exists():
        frames.append(pd.read_csv(SHIPPED_INE_BCCH, index_col=0).drop(columns=["foreign_prices"]))
    frames.extend(_online())
    if USER_DATA.exists():
        u = pd.read_csv(USER_DATA, index_col=0)
        frames.append(u.drop(columns=[c for c in u.columns if frames and c in frames[0].columns]))
    if not frames:
        return None
    d = pd.concat(frames, axis=1)
    return d


def observables(needed):
    """Estimation sample of the observables in `needed` (list of names as in the model files), transformed as in the estimation.

    Returns (DataFrame, missing): the DataFrame has one column per needed name when nothing is missing; `missing` lists the names that no
    input provides, with the reason, so the caller can skip the output and say what to add.
    """
    d = _levels()
    if d is None:
        return None, list(needed)
    assert d.index[0] == "2001Q3" and SAMPLE_END in d.index, "the sample must start in 2001Q3 and reach 2019Q4"
    n = d.index.get_loc(SAMPLE_END) + 1
    assert not d.iloc[:n].isna().any().any(), "the sample has missing values"
    missing = [c for c in needed if c not in d.columns]
    if missing:
        return None, missing
    o = d.iloc[:n].copy()
    if "hn_obs" in needed:
        # hours net of employment: employment from the unemployment rate (user input), as in the estimation
        if "unemp_rate_sa" not in d.columns:
            return None, ["unemp_rate_sa (needed to split hn_obs)"]
        u = d["unemp_rate_sa"].iloc[:n].to_numpy(float)
        e = 100 * np.log(1 - u / 100)
        e = e - e.mean()
        h = d["hn_obs"].iloc[:n].to_numpy(float) - e
        o["hn_obs"] = _line(h, n) + e - e[:n].mean()
    for v in needed:
        if v == "hn_obs":
            continue
        y = o[v].to_numpy(float)
        o[v] = _line(y, n) if v in TREND else y - y[:n].mean()
    return o[list(needed)], []
