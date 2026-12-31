"""Checks of the solver and of the likelihood at the point parameters. Exits with an error if a check fails.

1. Every model with a steady state at its point solves, the steady-state residual is tiny and the Blanchard-Kahn count holds.
2. A passive policy rule (inflation response 0.5, output response 0) is refused by the Blanchard-Kahn count (the solution is unique only
   with an active rule).
3. If the estimation-sample observables are available (see user_inputs/README.md), the log likelihood of RANK and TANK at the point
   equals the reference values of the paper's profile of the incidence parameter (LAMZ) to 1e-6.
"""
import sys

import common
import incidence
import likelihood
import solver

REFERENCE = {"rank_flex": -1994.4814328137618}        # log likelihood of the RANK, flexible wages, at the point
TANK_REFERENCE = {1: -1996.0975448728348, 0: -1991.9712892505722}   # TANK, flexible wages, LAMZ = 1 (official) and LAMZ = 0
bad = []


def ok(what, value, tol):
    passed = value < tol
    print(f"{'ok  ' if passed else 'FAIL'} {what}: {value:.2e}", flush=True)
    if not passed:
        bad.append(what)


P = common.load_point()
for name in common.MODELS:
    if name in common.EXCLUDED:
        print(f"skip {name}: {common.EXCLUDED[name]} (see README)", flush=True)
        continue
    M = solver.Mod(common.model_file(name))
    M.solve(P[name])
    ok(f"1. {name}: steady-state residual", M.resid, 1e-8)
    try:
        M.solve(dict(P[name], ALPHA_PI=0.5, ALPHA_Y=0.0))
        ok(f"2. {name}: passive rule refused", 1.0, 0.5)
    except ArithmeticError:
        ok(f"2. {name}: passive rule refused", 0.0, 0.5)

Y_REF = None
for name, label in (("rank_flex", "RANK flexible"),):
    Y, missing = likelihood.observables(solver.Mod(common.model_file(name)).solve(P[name])["varobs"])
    if Y is None:
        print(f"skip 3. {label} likelihood: observables not available ({', '.join(missing)}); see user_inputs/README.md", flush=True)
        continue
    r = solver.Mod(common.model_file(name)).solve(P[name])
    ll = likelihood.loglik(likelihood.covariance(r, len(Y)), Y.to_numpy(float).ravel())
    ok(f"3. {label}: log likelihood against the reference", abs(ll - REFERENCE[name]), 1e-6)
    for z in (1, 0):
        p = incidence.write_incidence_model("tank_flex", z)
        r = solver.Mod(p).solve(P["tank_flex"])
        ll = likelihood.loglik(likelihood.covariance(r, len(Y)), Y.to_numpy(float).ravel())
        ok(f"3. TANK flexible, LAMZ = {z}: log likelihood against the reference", abs(ll - TANK_REFERENCE[z]), 1e-6)
if bad:
    print("FAILED:", "; ".join(bad))
    sys.exit(1)
print("all checks passed")
