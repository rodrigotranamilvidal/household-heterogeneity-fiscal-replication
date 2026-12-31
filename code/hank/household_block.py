"""Household block of the flexible-wage HANK at the calibrated values.

Inputs, all in the package: parameters/hank_calibration.csv (hand-written calibrated values: share of households without wealth,
discount factor of savers, government debt and the income process) and output/hank/aggregate_flex.mat (steady state of the aggregate
block, written by code/hank/hank_steady_state.m, run first).

Output: output/hank/household_<variant>.mat, with the steady state of consumption (C), assets (A) and the productivity-weighted marginal
utility (LamU), and the Jacobians of C, A and LamU with respect to the interest factor (Rg), income of the savers (y), income of the
households without wealth (yN) and the Euler factor (X), over 600 quarters. Profits go to the savers only.

Run: python code/hank/household_block.py flex   (or calvo)
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from household import Population, agrid, rouwenhorst

ROOT = Path(__file__).resolve().parents[2]
GRID_Y = 0.581            # the asset grid scales with steady-state income over this constant
JAC_T = 600               # horizon of the Jacobians
N_INCOME = (7, 3)         # states of the persistent and of the transitory income component


def read_calibration(path=ROOT / "parameters" / "hank_calibration.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        return {row["parameter"]: float(row["value"]) for row in csv.DictReader(f)}


def read_steady_state(path):
    m = loadmat(path)
    names = [s.strip() for s in m["endo_names"]]
    ss = m["ss"].ravel()
    return {v: float(ss[names.index(v)]) for v in ("afund", "hRg", "sigf", "hy")}


def income_process(c):
    sd2 = c["SD2"]
    sd1 = np.sqrt(c["SD_TOT"] ** 2 - sd2 ** 2)
    e1, p1, _ = rouwenhorst(c["RHO1"], sd1, N_INCOME[0])
    e2, p2, _ = rouwenhorst(c["RHO2"], sd2, N_INCOME[1])
    return np.kron(e1, e2), np.kron(p1, p2)


def main(variant):
    steady = ROOT / "output" / "hank" / f"aggregate_{variant}.mat"
    if not steady.exists():
        print(f"needs {steady}: run code/hank/hank_steady_state.m in MATLAB first", flush=True)
        sys.exit(3)
    c = read_calibration()
    g = read_steady_state(steady)
    psi, beta, phi = c["psi"], c["beta"], 0.0          # phi: profits received per unit of income by households without wealth
    rg = g["hRg"]
    net = g["hy"] - g["sigf"]                          # wage bill less tax
    sig = g["sigf"]                                    # profits
    # income of the savers and of the households without wealth (weights: productivity is the same in both groups)
    y_savers = net + sig * (1 - psi * phi) / (1 - psi)
    y_nowealth = net + phi * sig
    e, P = income_process(c)
    grid = agrid(3000 * g["hy"] / GRID_Y, 200)
    pop = Population([beta], [1.0], e, P, grid, htm=psi)
    pop.types[0].steady_state(rg, y_savers)
    if psi > 0:
        pop.types[1].steady_state(rg, y_nowealth)
    js, jn = pop.types[0].jacobians(JAC_T), (pop.types[1].jacobians(JAC_T) if psi > 0 else None)
    a = pop.aggregate()
    out = {}
    for o in ("C", "LamU", "A"):
        for x in ("Rg", "X"):
            out[f"J_{o}_{x}"] = (1 - psi) * js[(o, x)] + (psi * jn[(o, x)] if psi > 0 else 0)
        out[f"J_{o}_y"] = (1 - psi) * js[(o, "y")]
        out[f"J_{o}_yN"] = psi * jn[(o, "y")] if psi > 0 else np.zeros_like(out[f"J_{o}_y"])
    out.update(C=a["C"], LamU=a["LamU"], A=a["A"], psi=psi, beta=beta, PROF_H=phi)
    (ROOT / "output" / "hank").mkdir(parents=True, exist_ok=True)
    savemat(ROOT / "output" / "hank" / f"household_{variant}.mat", out)
    print(f"household_{variant}: C = {a['C']:.5f}, A = {a['A']:.4f}, LamU = {a['LamU']:.5f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "flex")
