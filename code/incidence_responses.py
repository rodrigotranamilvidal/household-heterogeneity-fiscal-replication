"""Incidence of the fiscal shock (LAMZ) in the TANK at the point parameters: responses and checks (no data needed).

For LAMZ in a grid, the non-fiscal responses to the fiscal shock must be LAMZ times the responses of the baseline (LAMZ = 1), and must
vanish for LAMZ = 0. Writes output/tables/incidence_responses.csv (largest non-fiscal response by LAMZ) and exits with an error if a
check fails. The likelihood of the same grid is in likelihood_profile.py (needs the estimation-sample observables).
"""
import csv
import sys

import numpy as np

import common
import incidence
import solver

GRID = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5]
FISCAL_OBS = {"fbal_obs"}
SHOCK = "eps_zf"


def main():
    common.ensure_dirs()
    P = common.load_point()
    rows, bad = [], []
    for mk in common.MARKETS:
        name = f"tank_{mk}"
        if name in common.EXCLUDED:
            continue
        base = solver.Mod(common.model_file(name)).solve(P[name])
        obs, sh = base["varobs"], base["shocks"]
        nf = [i for i, v in enumerate(obs) if v not in FISCAL_OBS]
        k = sh.index(SHOCK)
        ref = base["Th"][:, nf, k]
        for z in GRID:
            r = solver.Mod(incidence.write_incidence_model(name, z)).solve(P[name])
            Tz = r["Th"][:, nf, sh.index(SHOCK)]
            big = float(np.abs(Tz).max())
            rows.append([name, z, f"{big:.6e}"])
            if z == 0 and big > 1e-9:
                bad.append(f"{name}: LAMZ = 0 moves a non-fiscal observable by {big:.2e}")
            err = float(np.abs(Tz - z * ref).max()) / max(float(np.abs(ref).max()), 1e-300)
            if err > 1e-8:
                bad.append(f"{name}: LAMZ = {z} is not LAMZ times the baseline (relative error {err:.1e})")
            print(f"{name} LAMZ={z}: largest non-fiscal response {big:.6f}", flush=True)
    with open(common.TABLES / "incidence_responses.csv", "w", newline="", encoding="ascii") as f:
        w = csv.writer(f)
        w.writerow(["model", "lamz", "largest_nonfiscal_response"])
        w.writerows(rows)
    if bad:
        print("FAILED:", "; ".join(bad))
        sys.exit(1)
    print("incidence checks passed; wrote", common.TABLES / "incidence_responses.csv")


if __name__ == "__main__":
    main()
