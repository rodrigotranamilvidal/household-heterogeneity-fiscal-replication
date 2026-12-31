"""Responses to the fiscal shock of RANK, TANK and HANK at the point parameters (no data, no estimation).

Shock: a lump-sum tax cut financed with debt, of 1 percent of quarterly GDP, the same in every model. Responses are the solution of each
model at its point, 20 quarters. Consumption is shown as cumulated growth; the policy rate and inflation are quarterly, in percentage
points; the government balance is in percent of quarterly GDP.
Writes output/figures/fiscal_shock.pdf and output/tables/fiscal_responses.csv.
"""
import csv
import sys

import numpy as np

import common
import figure_style as S
import solver

H = 20
SIZE = 0.01
SHOCK = "eps_zf"
VAR = [("gam_C_obs", True, "Consumption (%)"), ("pi_obs", False, "Inflation (pp)"), ("R_obs", False, "Policy rate (pp)"),
       ("fbal_obs", False, "Balance (% of GDP)")]
STY = {"rank": (S.GREY, (0, (1.2, 1.2))), "tank": (S.BLUE, (0, (5, 2))), "hank": (S.RUST, "-")}
TITLE = {"flex": "Flexible wages", "calvo": "Calvo wages", "search": "Search"}


def _text(x):
    """A character row of a MATLAB cell array, as a string."""
    a = np.asarray(x)
    while a.dtype == object and a.size == 1:
        a = np.asarray(a.ravel()[0])
    return "".join(str(c) for c in a.ravel()).strip()


def hank_responses(name, P):
    """Responses of the HANK from code/hank/hank_responses.m (output/hank/responses_<name>.mat), one standard deviation shocks."""
    from scipy.io import loadmat
    m = loadmat(common.OUT / "hank" / f"responses_{name}.mat")
    obs = [_text(x) for x in np.asarray(m["varobs"]).ravel()]
    sh = [_text(x) for x in np.asarray(m["shocks"]).ravel()]
    T = np.asarray(m["Th"], float)
    sd = P[name][f"stderr {SHOCK}"]
    x_fiscal = T[:, :, sh.index(SHOCK)] * SIZE / sd
    out = {}
    for v, cum, _ in VAR:
        if v not in obs:          # the fiscal balance is not a variable of the HANK model file
            out[v] = np.full(H, np.nan); continue
        x = x_fiscal[:, obs.index(v)]
        out[v] = (np.cumsum(x) if cum else x)[:H]
    write_hank_table(name, obs, sh, T, sd)
    return out, None


def write_hank_table(name, obs, sh, T, sd):
    """Responses of all observables of the HANK, 20 quarters: fiscal shock (1 per cent of quarterly GDP) and monetary shock (one s.d.)."""
    with open(common.TABLES / f"{name}_responses.csv", "w", newline="", encoding="ascii") as f:
        w = csv.writer(f)
        w.writerow(["shock", "variable"] + [f"q{t}" for t in range(1, H + 1)])
        for shock, scale in (("eps_zf", SIZE / sd), ("eps_eR", 1.0)):
            j = sh.index(shock)
            for i, v in enumerate(obs):
                w.writerow([shock, v] + [f"{val:.8g}" for val in T[:H, i, j] * scale])


def responses(name, P):
    if name.startswith("hank_"):
        return hank_responses(name, P)
    M = solver.Mod(common.model_file(name))
    r = M.solve(P[name])
    obs, sh = r["varobs"], r["shocks"]
    sd = P[name][f"stderr {SHOCK}"]
    T = r["Th"][:, :, sh.index(SHOCK)] * SIZE / sd
    out = {}
    for v, cum, _ in VAR:
        x = T[:, obs.index(v)]
        out[v] = (np.cumsum(x) if cum else x)[:H]
    return out, M.resid


def main():
    common.ensure_dirs()
    P = common.load_point()
    fig, ax = S.plt.subplots(4, 3, figsize=(S.WIDTH, 6.4), sharex=True, sharey="row", layout="constrained")
    rows = []
    missing = []
    for j, mk in enumerate(common.MARKETS):
        for st, (c, ls) in STY.items():
            name = f"{st}_{mk}"
            if name in common.EXCLUDED and st != "hank":
                print(f"skip {name}: {common.EXCLUDED[name]}", flush=True)
                continue
            if st == "hank" and not (common.OUT / "hank" / f"responses_{name}.mat").exists():
                print(f"skip {name}: needs the MATLAB output of code/hank/hank_responses.m", flush=True)
                missing.append(name)
                continue
            r, _ = responses(name, P)
            if st == "rank":
                for v, _, _ in VAR[:3]:
                    if np.abs(r[v]).max() >= 1e-6:
                        sys.exit(f"{name}: the fiscal shock moves {v}; the RANK should not respond outside the fiscal block")
                    r[v] = np.zeros(H)
            for i, (v, _, _) in enumerate(VAR):
                ax[i, j].plot(range(H), r[v], color=c, ls=ls, lw=1.4, label=st.upper(), zorder=3 if st != "rank" else 4)
            rows.append([name, f"{r['gam_C_obs'][0]:.6f}", f"{r['gam_C_obs'][-1]:.6f}", f"{r['pi_obs'][0]:.6f}", f"{r['R_obs'][0]:.6f}", f"{r['fbal_obs'][0]:.6f}"])
            print(f"{name}: impact consumption {r['gam_C_obs'][0]:+.4f}, inflation {r['pi_obs'][0]:+.4f}, rate {r['R_obs'][0]:+.4f}, balance {r['fbal_obs'][0]:+.4f}", flush=True)
        ax[0, j].set_title(TITLE[mk]); ax[3, j].set_xlabel("Quarters")
        for i, (_, _, lab) in enumerate(VAR):
            a = ax[i, j]
            a.axhline(0, color=S.INK, lw=0.5, zorder=1); a.set_xticks([0, 5, 10, 15]); a.set_xlim(0, H - 1)
            if j == 0:
                a.set_ylabel(lab)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3, handlelength=2.6)
    S.save(fig, "fiscal_shock")
    with open(common.TABLES / "fiscal_responses.csv", "w", newline="", encoding="ascii") as f:
        w = csv.writer(f)
        w.writerow(["model", "consumption_impact_pct", "consumption_cumulated_20q_pct", "inflation_impact_pp", "policy_rate_impact_pp", "balance_impact_pct_gdp"])
        w.writerows(rows)
    print("wrote", common.TABLES / "fiscal_responses.csv")
    if missing:
        print("SKIPPED HANK rows (missing input):", ", ".join(missing), flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
