"""Log likelihood of the RANK and of the TANK at the point parameters, and along the incidence grid (LAMZ), by wage market.

Needs the estimation-sample observables that are not shipped (user_inputs/README.md). If they are missing the program says which and
stops without error: run_all.py reports it as skipped. Nothing is estimated: the models are at the point parameters.
Writes output/tables/likelihood_profile.csv.
"""
import csv
import sys

import common
import incidence
import likelihood
import solver

GRID = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5]
N = 74


def main():
    common.ensure_dirs()
    P = common.load_point()
    rows = []
    for mk in common.MARKETS:
        rank, tank = f"rank_{mk}", f"tank_{mk}"
        if tank in common.EXCLUDED or rank in common.EXCLUDED:
            continue
        rv = solver.Mod(common.model_file(rank)).solve(P[rank])["varobs"]
        Y, missing = likelihood.observables(rv)
        if Y is None:
            print("skipped: observables missing:", ", ".join(missing), flush=True)
            print("add them to user_inputs/observables_user.csv (see user_inputs/README.md)", flush=True)
            return 3
        ll_rank = likelihood.loglik(likelihood.covariance(solver.Mod(common.model_file(rank)).solve(P[rank]), N), Y.to_numpy(float).ravel())
        rows.append([mk, "RANK", "", f"{ll_rank:.6f}", ""])
        for z in GRID:
            r = solver.Mod(incidence.write_incidence_model(tank, z)).solve(P[tank])
            Yt, _ = likelihood.observables(r["varobs"])
            ll = likelihood.loglik(likelihood.covariance(r, N), Yt.to_numpy(float).ravel())
            rows.append([mk, "TANK", z, f"{ll:.6f}", f"{ll - ll_rank:+.6f}"])
            print(f"{mk} TANK LAMZ={z}: log likelihood {ll:.4f}, TANK - RANK {ll - ll_rank:+.4f}", flush=True)
    with open(common.TABLES / "likelihood_profile.csv", "w", newline="", encoding="ascii") as f:
        w = csv.writer(f)
        w.writerow(["market", "structure", "lamz", "loglik", "gap_to_rank"])
        w.writerows(rows)
    print("wrote", common.TABLES / "likelihood_profile.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
