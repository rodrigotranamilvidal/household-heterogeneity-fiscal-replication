"""Household block of the HANK with search and matching (equations B1 to B10 of the model appendix).

Savers are employed or unemployed. In stationary units

    c^(-sigma) >= beta * E[ X' * c'^(-sigma) ],   c + a' = Rg * a + e * y_l ,   l in {E, U},

where the expectation runs over productivity and over next period's employment status: an employed
worker loses the job with probability sep', an unemployed worker is employed next period with
probability find' (= s * (1 - sep') in the notation of the paper). The block takes the sequences
{Rg, yE, yU, X, sep, find} and returns, besides consumption and assets, the three objects of the
bargaining block: the productivity-weighted marginal utility of the employed, the numerator of the
discount factor of the union, and the surplus from employment in utility units.

Timing: the distribution D is over (status, productivity, assets) at the start of the period, after
the transitions of the period. A change in sep or find at date s therefore moves the distribution
at date s directly, and the policies before s through expectations.
Jacobians by the fake-news algorithm of Auclert, Bardoczy, Rognlie and Straub (2021), extended to
transition probabilities that vary over time.
"""
from __future__ import annotations
import numpy as np
from household import _egm_interp, _push, lottery, stationary

INPUTS = ("Rg", "yE", "yU", "X", "sep", "find")


class HouseholdSAM:
    def __init__(self, beta, e, P, grid, sigma=1.0, htm=False):
        """htm=True: hand-to-mouth households, who consume their income and hold no wealth; beta is then
        used only to value the future (surplus from employment and union discount factor)."""
        self.beta, self.e, self.Pe, self.grid, self.sigma, self.htm = beta, e, P, grid, sigma, htm
        self.ne = len(e); self.emp = np.r_[np.ones(self.ne, bool), np.zeros(self.ne, bool)]
        self.ee = np.r_[e, e]

    def trans(self, sep, find):
        return np.kron(np.array([[1 - sep, sep], [find, 1 - find]]), self.Pe)

    def income(self, yE, yU):
        return np.r_[self.e * yE, self.e * yU]

    def u(self, c):
        return np.log(c) if self.sigma == 1 else c ** (1 - self.sigma) / (1 - self.sigma)

    # one backward step: policies and value today, given tomorrow's consumption policy and value
    def step(self, c_next, v_next, x, x_next):
        """x = inputs today (Rg, yE, yU); x_next = inputs tomorrow (X, sep, find, Rg)."""
        s = self.sigma; Pn = self.trans(x_next["sep"], x_next["find"])
        Euc = self.beta * x_next["X"] * (Pn @ c_next ** (-s))
        coh_endo = Euc ** (-1 / s) + self.grid[None, :]
        coh = x["Rg"] * self.grid[None, :] + self.income(x["yE"], x["yU"])[:, None]
        ap = np.empty_like(coh)
        if self.htm: ap[:] = 0.0
        else: _egm_interp(coh, coh_endo, self.grid, ap)
        c = coh - ap
        i, w = lottery(ap, self.grid)
        Ev = Pn @ v_next
        cont = w * np.take_along_axis(Ev, i, 1) + (1 - w) * np.take_along_axis(Ev, i + 1, 1)
        v = self.u(c) + self.beta * x_next["X"] / x_next["Rg"] * cont      # value per unit of the preference shock
        # expected marginal utility next period conditional on staying employed (for the union's discount factor)
        Pstay = np.kron(np.array([[1.0, 0.0], [0.0, 0.0]]), self.Pe)
        m = Pstay @ (self.ee[:, None] * c_next ** (-s))
        xi = self.beta * (w * np.take_along_axis(m, i, 1) + (1 - w) * np.take_along_axis(m, i + 1, 1))
        return c, ap, v, xi

    def push(self, D, ap):
        """Distribution after saving decisions, before the exogenous transitions."""
        i, w = lottery(ap, self.grid); Dn = np.empty_like(D); _push(D, i, w, Dn)
        return Dn

    def ss_inputs(self):
        return dict(self.x)

    def steady_state(self, Rg, yE, yU, sep, find, tol=1e-10):
        self.x = dict(Rg=Rg, yE=yE, yU=yU, X=Rg, sep=sep, find=find)
        x = self.x; K = 2 * self.ne
        coh = Rg * self.grid[None, :] + self.income(yE, yU)[:, None]
        c = getattr(self, "c", 0.2 * coh + 0.5 * self.income(yE, yU)[:, None]); v = getattr(self, "v", self.u(c) / (1 - self.beta))
        for it in range(3000000):
            cn, ap, vn, xi = self.step(c, v, x, x)
            if it % 10 == 0 and np.max(np.abs(cn - c)) < tol and np.max(np.abs(vn - v)) < 1e-8: break
            c, v = cn, vn
        P = self.trans(sep, find); PT = np.ascontiguousarray(P.T)
        D = getattr(self, "D", np.outer(stationary(P), np.ones(len(self.grid)) / len(self.grid)))
        if self.htm: D = np.zeros_like(c); D[:, 0] = stationary(P)
        i, w = lottery(ap, self.grid); Dn = np.empty_like(D)
        for it in range(5000000):
            _push(D, i, w, Dn); D2 = PT @ Dn
            if it % 20 == 0 and np.max(np.abs(D2 - D)) < 1e-13: break
            D = D2
        self.c, self.ap, self.v, self.xi, self.D, self.Dpre = cn, ap, vn, xi, D2, Dn.copy()
        return self

    def outputs(self, c=None, ap=None, v=None, xi=None):
        c = self.c if c is None else c; ap = self.ap if ap is None else ap
        v = self.v if v is None else v; xi = self.xi if xi is None else xi
        E = self.emp[:, None]; ne = self.ne
        surplus = np.zeros_like(c); surplus[:ne] = v[:ne] - v[ne:]            # v^E - v^U at the same (e, a)
        return {"C": c, "A": ap, "N": E * np.ones_like(c), "LamE": E * self.ee[:, None] * c ** (-self.sigma),
                "XiN": E * xi, "Surp": surplus}

    def aggregate(self):
        return {k: float(np.sum(self.D * val)) for k, val in self.outputs().items()}

    def _perturbed(self, inp, h, when):
        """Inputs today and tomorrow when input `inp` is raised by h at the date indicated by `when`
        ('today' or 'tomorrow'); X, sep and find enter the policy of a date through the next period."""
        x, xn = dict(self.x), dict(self.x)
        if when == "today" and inp in ("Rg", "yE", "yU"): x[inp] += h
        if when == "tomorrow" and inp in ("X", "sep", "find"): xn[inp] += h
        if when == "tomorrow" and inp == "Rg": xn["Rg"] += h            # Rg tomorrow enters the value recursion only
        return x, xn

    def jacobians(self, T=300, h=1e-5):
        ss = self.outputs(); names = list(ss); x0 = self.x
        P0 = self.trans(x0["sep"], x0["find"])
        D1_ss = P0.T @ self.push(self.D, self.ap)
        i, w = lottery(self.ap, self.grid)
        def expect(val):
            Pv = P0 @ val
            return w * np.take_along_axis(Pv, i, 1) + (1 - w) * np.take_along_axis(Pv, i + 1, 1)
        curlyE = {o: np.empty((T - 1,) + self.c.shape) for o in names}
        for o in names:
            val = ss[o]
            for u in range(T - 1):
                curlyE[o][u] = val; val = expect(val)
        J = {}
        for inp in INPUTS:
            curlyY = {o: np.zeros(T) for o in names}; curlyD = np.zeros((T,) + self.D.shape)
            c, v = self.c, self.v
            for u in range(T):
                if u == 0:
                    xt, xn = self._perturbed(inp, h, "today")
                elif u == 1:
                    xt, xn = self._perturbed(inp, h, "tomorrow")
                else:
                    xt, xn = x0, x0
                cu, apu, vu, xiu = self.step(c, v, xt, xn)
                if u == 0 and inp in ("X", "sep", "find"):
                    cu, apu, vu, xiu = self.c, self.ap, self.v, self.xi       # no effect on the policy of the same date
                c, v = cu, vu
                o_u = self.outputs(cu, apu, vu, xiu)
                # A change in sep or find at date s moves the distribution at date s directly. In the
                # fake-news recursion J[t, s] = F[t, s] + J[t-1, s-1] that direct effect belongs to
                # column 0 only (u = 0) and is carried to the other columns by the recursion; F[t, s]
                # for s >= 1 contains the anticipation effect through the policy of date 0 and nothing else.
                D0 = self.D
                if inp in ("sep", "find") and u == 0:
                    Ph = self.trans(x0["sep"] + h * (inp == "sep"), x0["find"] + h * (inp == "find"))
                    D0 = Ph.T @ self.Dpre
                for o in names:
                    curlyY[o][u] = (np.sum(D0 * o_u[o]) - np.sum(self.D * ss[o])) / h
                curlyD[u] = (P0.T @ self.push(D0, apu) - D1_ss) / h
            for o in names:
                F = np.empty((T, T)); F[0] = curlyY[o]
                F[1:] = np.tensordot(curlyE[o], curlyD, axes=([1, 2], [1, 2]))
                Jm = F.copy()
                for t in range(1, T): Jm[1:, t] += Jm[:-1, t - 1]
                J[(o, inp)] = Jm
        return J

    def brute_force(self, inp, s, T, h=1e-5):
        """Direct simulation of a one-time anticipated change of input `inp` at date s."""
        x0 = self.x
        def xs(t):
            x = dict(x0)
            if t == s: x[inp] += h
            return x
        pol = [None] * T; c, v = self.c, self.v
        for t in range(T - 1, -1, -1):
            if t > s:
                pol[t] = (self.c, self.ap, self.v, self.xi); continue
            c, ap, v, xi = self.step(c, v, xs(t), xs(t + 1)); pol[t] = (c, ap, v, xi)
        ss = self.aggregate(); path = {o: np.zeros(T) for o in ss}
        D = self.trans(xs(0)["sep"], xs(0)["find"]).T @ self.Dpre
        for t in range(T):
            o_t = self.outputs(*pol[t])
            for o in ss: path[o][t] = (np.sum(D * o_t[o]) - ss[o]) / h
            D = self.trans(xs(t + 1)["sep"], xs(t + 1)["find"]).T @ self.push(D, pol[t][1])
        return path
