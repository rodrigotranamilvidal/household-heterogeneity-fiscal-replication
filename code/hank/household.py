"""Household block of the HANK models (household equations of the model appendix).

Households differ in a permanent discount factor (types), in productivity (Markov chain) and in
wealth. One asset, no borrowing. In stationary units the problem of a household is

    c^(-sigma) >= beta_j * E[ X' * c'^(-sigma) ],  with equality if a' > 0,
    c + a' = Rg * a + e * y,

where Rg is the gross return on the fund net of trend growth, y is aggregate non-financial income
after tax and X is the factor that multiplies next period's marginal utility in the Euler equation
(X = Rg * varrho/varrho(-1) with sigma = 1). The block takes the sequences {Rg, y, X} as inputs and
returns aggregate consumption C, end-of-period assets A and the productivity-weighted average
marginal utility LamU. Steady state by the endogenous grid method; Jacobians by the fake-news
algorithm of Auclert, Bardoczy, Rognlie and Straub (2021).
"""
from __future__ import annotations
import numpy as np
from numba import njit


@njit(cache=True)
def _egm_interp(coh, coh_endo, grid, ap):
    """a'(e, a): invert the endogenous cash-on-hand grid row by row (both arrays are increasing)."""
    ne, na = coh.shape
    for k in range(ne):
        j = 0
        for i in range(na):
            x = coh[k, i]
            while j < na - 2 and coh_endo[k, j + 1] < x:
                j += 1
            v = grid[j] + (x - coh_endo[k, j]) * (grid[j + 1] - grid[j]) / (coh_endo[k, j + 1] - coh_endo[k, j])
            ap[k, i] = min(max(v, 0.0), grid[na - 1])


@njit(cache=True)
def _push(D, i, w, Dn):
    ne, na = D.shape
    Dn[:, :] = 0.0
    for k in range(ne):
        for j in range(na):
            Dn[k, i[k, j]] += D[k, j] * w[k, j]
            Dn[k, i[k, j] + 1] += D[k, j] * (1.0 - w[k, j])


def rouwenhorst(rho: float, sd: float, n: int):
    """Markov chain for log e ~ AR(1) with autocorrelation rho and stationary s.d. sd; E[e] = 1."""
    if n == 1:
        return np.ones(1), np.ones((1, 1)), np.ones(1)
    p = (1 + rho) / 2
    P = np.array([[p, 1 - p], [1 - p, p]])
    for m in range(3, n + 1):
        Q = np.zeros((m, m))
        Q[:-1, :-1] += p * P; Q[:-1, 1:] += (1 - p) * P; Q[1:, :-1] += (1 - p) * P; Q[1:, 1:] += p * P
        Q[1:-1] /= 2; P = Q
    x = np.linspace(-1, 1, n) * sd * np.sqrt(n - 1)
    pi = stationary(P)
    e = np.exp(x); e /= pi @ e
    return e, P, pi


def stationary(P: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    return pi / pi.sum()


def agrid(amax: float, n: int) -> np.ndarray:
    """Asset grid with more points near the borrowing limit (zero)."""
    return np.exp(np.linspace(np.log(0.25), np.log(amax + 0.25), n)) - 0.25


def lottery(ap: np.ndarray, grid: np.ndarray):
    """Index and weight on the lower grid point for each policy value (Young, 2010)."""
    i = np.clip(np.searchsorted(grid, ap, side="right") - 1, 0, len(grid) - 2)
    w = np.clip((grid[i + 1] - ap) / (grid[i + 1] - grid[i]), 0, 1)
    return i, w


class Household:
    """One permanent type: discount factor beta, exogenous chain (e, P)."""

    def __init__(self, beta, e, P, grid, sigma=1.0):
        self.beta, self.e, self.P, self.grid, self.sigma = beta, e, P, grid, sigma
        self.pi = stationary(P)

    # ---- one backward step: policy today given consumption policy tomorrow
    def step(self, c_next, Rg, y, X_next):
        s = self.sigma
        Euc = self.beta * X_next * (self.P @ c_next ** (-s))        # expected marginal utility at each a'
        c_endo = Euc ** (-1 / s)
        coh_endo = c_endo + self.grid[None, :]                      # cash on hand that makes a' optimal
        coh = Rg * self.grid[None, :] + (self.e * y)[:, None]
        ap = np.empty_like(coh)
        _egm_interp(coh, coh_endo, self.grid, ap)
        return coh - ap, ap

    def forward(self, D, ap):
        """Distribution over (e, a) at the start of next period."""
        i, w = lottery(ap, self.grid)
        Dn = np.empty_like(D)
        _push(D, i, w, Dn)
        return self.P.T @ Dn

    def steady_state(self, Rg, y, tol=1e-10, maxit=2000000):
        coh = Rg * self.grid[None, :] + (self.e * y)[:, None]
        c = getattr(self, "c", 0.2 * coh + 0.5 * (self.e * y)[:, None])
        for it in range(maxit):
            cn, ap = self.step(c, Rg, y, Rg)
            if np.max(np.abs(cn - c)) < tol: break
            c = cn
        else:
            raise RuntimeError("policy did not converge")
        D = getattr(self, "D", np.outer(self.pi, np.ones(len(self.grid)) / len(self.grid)))
        i, w = lottery(ap, self.grid); Dn = np.empty_like(D); PT = np.ascontiguousarray(self.P.T)
        for it in range(5000000):
            _push(D, i, w, Dn); Dn = PT @ Dn
            if it % 20 == 0 and np.max(np.abs(Dn - D)) < 1e-13: break
            D, Dn = Dn, D
        else:
            raise RuntimeError("distribution did not converge")
        self.c, self.ap, self.D, self.Rg, self.y = cn, ap, Dn, Rg, y
        return self

    def outputs(self, c=None, ap=None):
        c = self.c if c is None else c; ap = self.ap if ap is None else ap
        return {"C": c, "A": ap, "LamU": self.e[:, None] * c ** (-self.sigma)}

    def aggregate(self):
        return {k: float(np.sum(self.D * v)) for k, v in self.outputs().items()}

    # ---- fake-news Jacobians of the outputs with respect to {Rg, y, X}
    def jacobians(self, T=300, h=1e-5):
        Rg, y = self.Rg, self.y
        out_ss = self.outputs(); names = list(out_ss)
        D1_ss = self.forward(self.D, self.ap)
        # expectation vectors: curlyE[o][u] = expected value of output o, u periods ahead, by state today
        curlyE = {o: np.empty((T - 1,) + self.c.shape) for o in names}
        i, w = lottery(self.ap, self.grid)
        def expect(v):                                   # E[v(e', a') | e, a] under the steady-state policy
            Pv = self.P @ v
            return w * np.take_along_axis(Pv, i, 1) + (1 - w) * np.take_along_axis(Pv, i + 1, 1)
        for o in names:
            v = out_ss[o]
            for u in range(T - 1):
                curlyE[o][u] = v; v = expect(v)
        J = {}
        for inp in ("Rg", "y", "X"):
            curlyY = {o: np.zeros(T) for o in names}; curlyD = np.zeros((T,) + self.D.shape)
            c = self.c
            for u in range(T):
                if u == 0:
                    if inp == "X":
                        cu, apu = self.c, self.ap           # a shock to X at s does not move the policy at s
                    else:
                        cu, apu = self.step(self.c, Rg + h * (inp == "Rg"), y + h * (inp == "y"), Rg)
                elif u == 1 and inp == "X":
                    cu, apu = self.step(self.c, Rg, y, Rg + h)
                else:
                    cu, apu = self.step(c, Rg, y, Rg)
                c = cu
                o_u = self.outputs(cu, apu)
                for o in names:
                    curlyY[o][u] = np.sum(self.D * (o_u[o] - out_ss[o])) / h
                curlyD[u] = (self.forward(self.D, apu) - D1_ss) / h
            for o in names:
                F = np.empty((T, T)); F[0] = curlyY[o]
                F[1:] = np.tensordot(curlyE[o], curlyD, axes=([1, 2], [1, 2]))
                Jm = F.copy()
                for t in range(1, T):
                    Jm[1:, t] += Jm[:-1, t - 1]
                J[(o, inp)] = Jm
        return J

    # ---- direct simulation of a one-time anticipated shock, to check the Jacobians
    def brute_force(self, inp, s, T, h=1e-5):
        Rg, y = self.Rg, self.y
        pol = [None] * T; c = self.c
        for t in range(T - 1, -1, -1):
            if t > s:
                pol[t] = (self.c, self.ap); continue
            c, ap = self.step(c, Rg + h * (inp == "Rg" and t == s), y + h * (inp == "y" and t == s),
                              Rg + h * (inp == "X" and t + 1 == s))
            pol[t] = (c, ap)
        D = self.D; ss = self.aggregate(); path = {o: np.zeros(T) for o in ss}
        for t in range(T):
            o_t = self.outputs(*pol[t])
            for o in ss: path[o][t] = (np.sum(D * o_t[o]) - ss[o]) / h
            D = self.forward(D, pol[t][1])
        return path


class HandToMouth:
    """Households that consume their non-financial income every period and hold no wealth.

    It is the limit of an impatient type whose borrowing limit always binds, and the heterogeneous-agent
    counterpart of the non-Ricardian households of the TANK models: c = e * y, a' = 0.
    """

    def __init__(self, e, P, sigma=1.0):
        self.e, self.P, self.sigma = e, P, sigma
        self.pi = stationary(P)

    def steady_state(self, Rg, y):
        self.Rg, self.y = Rg, y
        self.c = (self.e * y)[:, None]; self.ap = np.zeros_like(self.c); self.D = self.pi[:, None]
        self.grid = np.array([0.0, 1.0])
        return self

    def aggregate(self):
        return {"C": float(self.pi @ self.e) * self.y, "A": 0.0,
                "LamU": float(self.pi @ (self.e * (self.e * self.y) ** (-self.sigma)))}

    def jacobians(self, T=300):
        I = np.eye(T); Z = np.zeros((T, T)); a = self.aggregate()
        J = {(o, x): Z for o in ("C", "A", "LamU") for x in ("Rg", "y", "X")}
        J[("C", "y")] = I * float(self.pi @ self.e)
        J[("LamU", "y")] = -self.sigma * a["LamU"] / self.y * I
        return J

    def patience_bound(self):
        """Largest discount factor for which the limit binds in every state: beta * Rg * E[(c/c')^sigma] < 1."""
        g = (self.P @ (self.e ** (-self.sigma))) * self.e ** self.sigma
        return float(1 / (self.Rg * g.max()))


class Population:
    """Savers of one or more permanent types, with weights nu, and optionally a share of hand-to-mouth households."""

    def __init__(self, betas, nu, e, P, grid, sigma=1.0, htm=0.0):
        self.types = [Household(b, e, P, grid, sigma) for b in betas]
        self.nu = np.asarray(nu, float) * (1 - htm); self.e, self.grid = e, grid
        self.htm = htm
        if htm > 0:
            self.types.append(HandToMouth(e, P, sigma)); self.nu = np.append(self.nu, htm)

    def steady_state(self, Rg, y):
        for t in self.types: t.steady_state(Rg, y)
        self.y = y
        return self

    def aggregate(self):
        a = [t.aggregate() for t in self.types]
        return {k: float(sum(n * x[k] for n, x in zip(self.nu, a))) for k in a[0]}

    def jacobians(self, T=300):
        Js = [t.jacobians(T) for t in self.types]
        return {k: sum(n * J[k] for n, J in zip(self.nu, Js)) for k in Js[0]}

    def moments(self):
        """Distributional moments: share at the limit, liquidity share, MPC, Gini and top shares of wealth."""
        w, a, mpc, low, lim = [], [], [], [], []
        for n, t in zip(self.nu, self.types):
            if isinstance(t, HandToMouth):
                k = len(t.e); w.append(n * t.pi); a.append(np.zeros(k)); mpc.append(np.ones(k))
                low.append(np.ones(k, bool)); lim.append(np.ones(k, bool)); continue
            D = n * t.D
            dc = np.gradient(t.c, t.Rg * t.grid, axis=1, edge_order=1)
            dc[:, 0] = (t.c[:, 1] - t.c[:, 0]) / (t.Rg * (t.grid[1] - t.grid[0]))
            w.append(D.ravel()); a.append(t.ap.ravel()); mpc.append(dc.ravel())
            low.append((t.ap <= 0.05 * (t.e * t.y)[:, None]).ravel()); lim.append((t.ap <= 1e-9).ravel())
        w, a, mpc, low, lim = map(np.concatenate, (w, a, mpc, low, lim))
        o = np.argsort(a, kind="stable"); cw = np.cumsum(w[o]); ca = np.cumsum(w[o] * a[o]); tot = ca[-1]
        lor = np.interp([0.5, 0.9], cw, ca / tot)
        gini = 1 - np.sum((cw - np.concatenate([[0], cw[:-1]])) * (ca + np.concatenate([[0], ca[:-1]]))) / tot
        A = self.aggregate()["A"]
        return {"at_limit": float(w @ lim), "liq_le_5pct": float(w @ low), "mpc": float(w @ mpc),
                "gini": float(gini), "top10": float(1 - lor[1]), "bottom50": float(lor[0]),
                "share_by_type": [float(n * t.aggregate()["A"] / A) for n, t in zip(self.nu, self.types)]}
