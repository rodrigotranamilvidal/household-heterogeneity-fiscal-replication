"""Household block of the search HANK at the calibrated values.

Households without wealth share a fraction s of their non-financial income between employed and unemployed members, so that
consumption falls by the share DROP_SEARCH in unemployment (Graves, 2025, table 1). Savers are employed or unemployed
(code/hank/household_sam.py). Households without wealth have no assets: their block is a scalar recursion for the value of a job,
derived for this package (no exact precedent in the literature).

Inputs, all in the package: parameters/hank_calibration.csv (psi_search, beta_search, DROP_SEARCH) and output/hank/aggregate_search.mat
(steady state of the aggregate block, written by code/hank/hank_steady_state.m, run first).

Output: output/hank/household_search.mat: the steady-state objects of the bargaining block (ss_C, ss_LamE, ss_XiU, ss_Shh, ss_A)
and the Jacobians of consumption, assets, employment and of the three bargaining objects with respect to the inputs (Rg, yE, yU,
X, sep, find, yEN, yUN), over 600 quarters.

Run: python code/hank/household_search_block.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from household import agrid, rouwenhorst
from household_sam import INPUTS, HouseholdSAM

ROOT = Path(__file__).resolve().parents[2]
JAC_T = 600
N_INCOME = (7, 3)
GRID_Y = 0.581
ALL = INPUTS + ("yEN", "yUN")
NAMES = ("C", "A", "N", "LamE", "XiN", "Surp")


def read_calibration(path=ROOT / "parameters" / "hank_calibration.csv"):
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        return {row["parameter"]: float(row["value"]) for row in csv.DictReader(f)}


def read_steady_state(path):
    m = loadmat(path)
    names = [s.strip() for s in m["endo_names"]]
    ss = m["ss"].ravel()
    params = dict(zip([s.strip() for s in m["param_names"]], m["params"].ravel()))
    val = lambda v: float(ss[names.index(v)])
    lvl = lambda v: float(np.exp(ss[names.index(v)]))
    return val, lvl, params


def income_process(c):
    sd2 = c["SD2"]
    sd1 = np.sqrt(c["SD_TOT"] ** 2 - sd2 ** 2)
    e1, p1, _ = rouwenhorst(c["RHO1"], sd1, N_INCOME[0])
    e2, p2, _ = rouwenhorst(c["RHO2"], sd2, N_INCOME[1])
    return np.kron(e1, e2), np.kron(p1, p2)


class NoWealth:
    """Households without wealth, per unit of mass (scalar recursion in the value of a job)."""

    def __init__(self, beta, s, yEN, yUN, Rg, sep, find):
        self.b, self.s = beta, s
        self.x = dict(yEN=yEN, yUN=yUN, X=Rg, Rg=Rg, sep=sep, find=find)
        self.N = find / (sep + find)
        self.S = self.flow(yEN, yUN, self.N) / (1 - beta * (1 - sep - find))
        self.yEN, self.yUN = yEN, yUN

    def flow(self, a, b, N):
        return np.log(a) - np.log(b) + (self.s / (1 - self.s)) * (a - b) * (N / a + (1 - N) / b)

    def out(self, a, b, N, S, a1):
        return {"C": N * a + (1 - N) * b, "A": 0 * N, "N": N, "LamE": N / a, "XiN": self.b * N / a1, "Surp": N * S}

    def aggregate(self):
        return {k: float(v) for k, v in self.out(self.yEN, self.yUN, self.N, self.S, self.yEN).items()}

    def jacobians(self, T, h=1e-6):
        J = {}
        I = np.eye(T + 1, T)
        for inp in ALL:
            if inp not in self.x:
                for o in NAMES:
                    J[(o, inp)] = np.zeros((T, T))
                continue
            d = {}
            for sg in (1, -1):
                x = {k: v + sg * h * I * (k == inp) for k, v in self.x.items()}
                N = np.empty((T, T))
                prev = np.full(T, self.N)
                for t in range(T):
                    prev = prev * (1 - x["sep"][t]) + (1 - prev) * x["find"][t]
                    N[t] = prev
                S = np.empty((T, T))
                nxt = np.full(T, self.S)
                for t in range(T - 1, -1, -1):
                    nxt = self.flow(x["yEN"][t], x["yUN"][t], N[t]) + self.b * x["X"][t + 1] / x["Rg"][t + 1] * (
                        1 - x["sep"][t + 1] - x["find"][t + 1]) * nxt
                    S[t] = nxt
                d[sg] = self.out(x["yEN"][:T], x["yUN"][:T], N, S, x["yEN"][1:])
            for o in NAMES:
                J[(o, inp)] = (d[1][o] - d[-1][o]) / (2 * h) if o != "A" else np.zeros((T, T))
        return J


def main():
    steady = ROOT / "output" / "hank" / "aggregate_search.mat"
    if not steady.exists():
        print(f"needs {steady}: run code/hank/hank_steady_state.m with 'search' in MATLAB first", flush=True)
        sys.exit(3)
    c = read_calibration()
    val, lvl, params = read_steady_state(steady)
    psi, beta, drop, phi = c["psi_search"], c["beta_search"], c["DROP_SEARCH"], 0.0
    wh = lvl("w") * lvl("h")
    BU = params["BU"]
    tax, SIG, n, u = val("taxn"), val("sigf"), lvl("n"), val("u")
    Rg, sep, find, A_T = val("hRg"), val("hsep"), val("hfind"), val("afund")
    E, U = wh - tax, BU - tax
    Y = n * E + u * U
    s = ((1 - drop) * E - U) / ((1 - drop) * (E - Y) + (Y - U))      # share shared inside households without wealth
    yEN, yUN = (1 - s) * E + s * Y + phi * SIG, (1 - s) * U + s * Y + phi * SIG
    yE, yU = E + SIG * (1 - psi * phi) / (1 - psi), U + SIG * (1 - psi * phi) / (1 - psi)
    e, P = income_process(c)
    grid = agrid(3000 * val("hyE") / GRID_Y, 200)

    pop = HouseholdSAM(beta, e, P, grid)
    pop.steady_state(Rg, yE, yU, sep, find)
    q = pop
    w = NoWealth(beta, s, yEN, yUN, Rg, sep, find)
    qa, wa = q.aggregate(), w.aggregate()
    a = {k: (1 - psi) * qa[k] + psi * wa[k] for k in NAMES}
    print(f"household_search: psi={psi:.5f} beta={beta:.6f} s={s:.4f} wealth {a['A']:.4f} (target {A_T:.4f}) "
          f"C {a['C']:.5f} N {a['N']:.5f}", flush=True)

    Js = q.jacobians(JAC_T)
    Jw = w.jacobians(JAC_T)
    Z = np.zeros((JAC_T, JAC_T))
    J = {(o, i): (1 - psi) * Js.get((o, i), Z) + psi * Jw[(o, i)] for o in NAMES for i in ALL}
    L, S0, X0, N0 = a["LamE"], a["Surp"], a["XiN"], a["N"]
    out = dict(psi=psi, beta=beta, PROF_H=phi, SHARE_H=s, ss_C=a["C"], ss_LamE=L / N0, ss_XiU=X0 / L, ss_Shh=S0 / L, ss_A=a["A"])
    for i in ALL:
        out[f"J_C_{i}"], out[f"J_A_{i}"], out[f"J_N_{i}"] = J[("C", i)], J[("A", i)], J[("N", i)]
        out[f"J_LamE_{i}"] = J[("LamE", i)] / N0 - L / N0 ** 2 * J[("N", i)]
        out[f"J_XiU_{i}"] = J[("XiN", i)] / L - X0 / L ** 2 * J[("LamE", i)]
        out[f"J_Shh_{i}"] = J[("Surp", i)] / L - S0 / L ** 2 * J[("LamE", i)]
    (ROOT / "output" / "hank").mkdir(parents=True, exist_ok=True)
    savemat(ROOT / "output" / "hank" / "household_search.mat", out)
    print("household_search written", flush=True)


if __name__ == "__main__":
    main()
