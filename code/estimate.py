"""OPTIONAL, run only with `python run_all.py --estimate`. NOT TESTED in this build.

Random-walk Metropolis-Hastings on the log posterior (the likelihood of likelihood.py plus the priors written in each model file),
started at the point parameters. Chains are written to output/estimate/ and are NOT shipped: they are a by-product of the user's run.
Option --draws N sets the number of draws (default 2000). The proposal scale is 5 percent of the current value (or of 1 percent of the prior standard deviation when that is larger),
a placeholder that has not been tuned. Bands and posterior tables of the paper are NOT produced by this program.
"""
import argparse
import csv

import numpy as np

import common
import likelihood
import solver

OUT = common.OUT / "estimate"


def prior_sd(p):
    """Standard deviation of a prior, used to scale the proposal (0.1 if the prior has no finite scale)."""
    a = p["a"]
    if p["pdf"] == "uniform":
        return (a[-1] - a[-2]) / np.sqrt(12)
    return a[1] if np.isfinite(a[1]) else 0.1


def run(name, draws, seed, P):
    M = solver.Mod(common.model_file(name))
    prior_names = [p["name"] for p in M.prior]
    start = dict(P[name])
    r = M.solve(start)
    Y, missing = likelihood.observables(r["varobs"])
    if Y is None:
        raise SystemExit(f"{name}: observables missing ({', '.join(missing)}); see user_inputs/README.md")
    y = Y.to_numpy(float).ravel()

    def logpost(q):
        try:
            s = M.solve(q)
        except ArithmeticError:
            return -np.inf
        lp = sum(M.logprior(q).values())
        if not np.isfinite(lp):
            return -np.inf
        return likelihood.loglik(likelihood.covariance(s, len(Y)), y) + lp

    rng = np.random.default_rng(seed)
    cur = np.array([start[n] for n in prior_names])
    scale = 0.05 * np.maximum(np.abs(cur), 0.01 * np.array([prior_sd(p) for p in M.prior]))
    lcur = logpost(dict(start))
    chain, acc = [], 0
    for _ in range(draws):
        prop = cur + scale * rng.standard_normal(len(cur))
        q = dict(start, **dict(zip(prior_names, prop)))
        lp = logpost(q)
        if np.log(rng.uniform()) < lp - lcur:
            cur, lcur = prop, lp; acc += 1
        chain.append(np.r_[lcur, cur])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"chain_{name}.csv", "w", newline="", encoding="ascii") as f:
        w = csv.writer(f); w.writerow(["logpost"] + prior_names); w.writerows(chain)
    print(f"{name}: {draws} draws, acceptance {acc / draws:.2f}, written to {OUT}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--models", nargs="*", default=[m for m in common.MODELS if m not in common.EXCLUDED])
    a = ap.parse_args(argv)
    P = common.load_point()
    for m in a.models:
        run(m, a.draws, a.seed, P)


if __name__ == "__main__":
    main()
