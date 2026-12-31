"""First-order solution of a .mod file in Python (no MATLAB and no Dynare installation needed).

Reads the parameters, steady_state_model, model, varobs, shocks and estimated_params blocks of a model file, takes the derivatives by
complex step, solves the linear rational expectations system by ordered QZ (the number of stable roots is checked against the number of
forward-looking variables: Blanchard-Kahn) and returns the responses of the observables to each shock, one standard deviation,
600 quarters, together with the measurement-error variances. The log prior of a parameter vector is also computed here.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(_v, "1")
import re
import numpy as np
from scipy.linalg import ordqz
from scipy.optimize import brentq
from scipy.special import betaln, gammaln, ndtr, ndtri

FUN = dict(exp=np.exp, log=np.log, sqrt=np.sqrt, normcdf=ndtr, norminv=ndtri)
PY = lambda s: s.replace("^", "**").strip()


class Mod:
    def __init__(self, path):
        t = open(path, encoding="cp1252").read(); t = re.sub(r"/\*.*?\*/", "", t, flags=re.S); t = re.sub(r"(//|%)[^\n]*", "", t)
        assert "@#" not in t, "macro directives are not supported"
        def cut(name):
            nonlocal t
            m = re.search(rf"\b{name}\s*(\([^)]*\))?\s*;(.*?)\bend\s*;", t, re.S); t = t[:m.start()] + t[m.end():]; return [" ".join(x.split()) for x in m.group(2).split(";") if x.strip()]
        ss, model, shocks, est = (cut(k) for k in ("steady_state_model", "model", "shocks", "estimated_params"))
        self.var, self.exo, self.par, self.obs, self.calib = [], [], [], [], []
        for s in (" ".join(x.split()) for x in t.split(";")):
            k = s.split(" ", 1)[0]
            if k in ("var", "varexo", "parameters", "varobs"): dict(var=self.var, varexo=self.exo, parameters=self.par, varobs=self.obs)[k].extend(s.split()[1:])
            elif re.match(r"\w+\s*=", s): self.calib.append(tuple(x.strip() for x in s.split("=", 1)))
        self.ss = [(a.strip(), compile(PY(b), a, "eval")) for a, b in (x.split("=", 1) for x in ss)]
        self.sd = [(m.group(1), PY(m.group(2))) for m in (re.fullmatch(r"var (\w+) ?; ?stderr (.+)", f"{shocks[i]}; {shocks[i + 1]}") for i in range(0, len(shocks), 2))]
        self.prior = [self._prior(x) for x in est]
        iv = {v: i for i, v in enumerate(self.var)}; loc, eqs, self.aux = [], [], {}
        def idx(m):
            v, k = m.group(1), int(m.group(2) or 0)
            if v not in iv: return m.group(0)
            assert k <= 1, "leads above one are not supported"
            while k < -1:                                                   # lags above one: auxiliary variables
                a = f"{v}_L{-k - 1}"
                if a not in iv:
                    for j in range(1, -k):
                        q = f"{v}_L{j}"
                        if q not in iv: iv[q] = len(iv); self.aux[q] = v if j == 1 else f"{v}_L{j - 1}"
                v, k = a, -1
            return f"Y[{k + 1}][{iv[v]}]"
        for e in model:
            e = re.sub(r"steady_state\s*\(\s*(\w+)\s*\)", r"SS_\1", e, flags=re.I); lo = e.startswith("#"); a, b = e.lstrip("# ").split("=", 1)
            c = lambda s: PY(re.sub(r"\b([A-Za-z_]\w*)\b(?:\(\s*([+-]\d+)\s*\))?", idx, s))
            loc.append((a.strip(), compile(c(b), a, "eval"))) if lo else eqs.append(compile(f"({c(a)})-({c(b)})", e[:60], "eval"))
        self.loc, self.eqs, self.iv, self.n = loc, eqs, iv, len(iv)
        assert len(eqs) == len(self.var), f"{len(eqs)} equations, {len(self.var)} variables"

    @staticmethod
    def _prior(x):
        f = [q.strip() for q in x.split(",")]; i = next(j for j, q in enumerate(f) if q.endswith("_pdf")); ev = lambda s: float(eval(s, dict(inf=np.inf))) if s else np.nan
        nm = re.sub(r"\s+", " ", f[0]); return dict(name=nm, pdf=f[i][:-4], a=[ev(q) for q in f[i + 1:]])

    def solve(self, q):
        """q: {name as in estimated_params: value}. Returns the responses (600 quarters, one standard deviation) and the measurement errors."""
        P = dict(FUN)
        for k, e in self.calib: P[k] = eval(PY(e), P)
        P.update({k: v for k, v in q.items() if not k.startswith("stderr ")}); S = dict(P)
        for k, c in self.ss: S[k] = eval(c, S)
        y = np.array([S.get(v, 0.0) for v in self.var] + [0.0] * len(self.aux)); P.update({k: v for k, v in S.items() if k not in self.iv and k != "__builtins__"})
        P.update({f"SS_{v}": S.get(v, 0.0) for v in self.var})
        for a, b in self.aux.items(): y[self.iv[a]] = y[self.iv[b]]
        n, ne = self.n, len(self.exo); Y = np.repeat(y[None].astype(complex), 3, 0); P["Y"] = Y; P.update({e: 0j for e in self.exo})
        def res():
            for k, c in self.loc: P[k] = eval(c, P)
            return np.array([eval(c, P) for c in self.eqs] + [Y[1][self.iv[a]] - Y[0][self.iv[b]] for a, b in self.aux.items()])
        self.resid = float(np.abs(res()).max()); assert self.resid < 1e-8, f"steady state residual {self.resid:.1e}"
        J = np.empty((3, n, n)); D = np.empty((n, ne)); d = 1e-30j
        for l in range(3):
            for j in range(n): o = Y[l, j]; Y[l, j] = o + d; J[l, :, j] = res().imag / 1e-30; Y[l, j] = o
        for j, e in enumerate(self.exo): P[e] = d; D[:, j] = res().imag / 1e-30; P[e] = 0j
        I, O = np.eye(n), np.zeros((n, n)); C, B, A = J
        _, _, al, be, _, Z = ordqz(np.block([[-B, -C], [I, O]]), np.block([[A, O], [O, I]]), sort=lambda a, b: np.abs(a) < (1 - 1e-9) * np.abs(b), output="complex")
        k = int((np.abs(al) < (1 - 1e-9) * np.abs(be)).sum())
        if k != n: raise ArithmeticError(f"Blanchard-Kahn: {k} stable roots, {n} needed")
        G = np.linalg.solve(Z[n:, :n].T, Z[:n, :n].T).T.real; R = -np.linalg.solve(A @ G + B, D)
        assert np.abs(A @ G @ G + B @ G + C).max() < 1e-6 * max(1, np.abs(J).max()), "the solution does not satisfy the system"
        sd = {k: eval(e, P) for k, e in self.sd}; sd.update({k[7:]: v for k, v in q.items() if k.startswith("stderr ")})
        X = R * np.array([sd.get(e, 0.0) for e in self.exo]); o = [self.iv[v] for v in self.obs]; Th = np.empty((600, len(o), ne))
        for t in range(600): Th[t] = X[o]; X = G @ X
        return dict(Th=Th, H=np.array([sd.get(v, 0.0) ** 2 for v in self.obs]), varobs=list(self.obs), shocks=list(self.exo), loglik=None)

    def logprior(self, q):
        return {p["name"]: _logpdf(p["pdf"], p["a"], q[p["name"]]) for p in self.prior}


def _logpdf(k, a, x):
    m, s = a[0], a[1]
    if k == "normal": return -0.5 * np.log(2 * np.pi) - np.log(s) - 0.5 * ((x - m) / s) ** 2
    if k == "beta":
        c = m * (1 - m) / s ** 2 - 1; p, r = m * c, (1 - m) * c; return (p - 1) * np.log(x) + (r - 1) * np.log(1 - x) - betaln(p, r)
    if k == "uniform": lo, hi = a[-2:]; return -np.log(hi - lo) if lo <= x <= hi else -np.inf
    assert k == "inv_gamma", k                                                # type 1: s and nu as in Dynare
    if np.isinf(s): nu, S = 2.0, 2 * m ** 2 / np.pi
    else:
        g = lambda v: np.log((s ** 2 + m ** 2) * (v - 2) / 2) + 2 * (gammaln((v - 1) / 2) - gammaln(v / 2)) - np.log(m ** 2)
        nu = brentq(g, 2 + 1e-8, 1e6); S = (s ** 2 + m ** 2) * (nu - 2)
    return np.log(2) - gammaln(nu / 2) - nu / 2 * np.log(2 / S) - (nu + 1) * np.log(x) - S / (2 * x ** 2)
