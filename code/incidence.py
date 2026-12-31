"""Incidence of the fiscal shock on households without wealth (the parameter LAMZ).

LAMZ is the tax caused by the fiscal shock that a household without wealth pays, relative to the equal lump sum: LAMZ = 1 is the model
of the baseline (models/tank_*.mod); LAMZ = 0 makes the shock fall only on the other households. The function writes a copy of a TANK
model file with the extra block for LAMZ; it changes nothing else.
"""
import re

from common import WORK


def _one(pattern, repl, text, what):
    text, n = re.subn(pattern, repl, text, count=1, flags=re.M)
    assert n == 1, f"{what}: pattern not found"
    return text


def incidence_text(t, lamz):
    """Model text with LAMZ set to the number `lamz` (a number, not 'free')."""
    assert "eps_zf" in t, "LAMZ needs a TANK with the fiscal shock"
    nl = "\n"

    def before_end(block, text, u):
        start = re.search(rf"^{block}\s*;", u, re.M).end()
        end = re.compile(r"^end\s*;", re.M).search(u, start).start()
        return u[:end] + text + u[end:]

    decl = nl.join(["var dbg dtx;", "parameters LAMZ;", f"LAMZ = {lamz};", ""])
    t = _one(r"^model\s*;", lambda m: decl + m.group(0), t, "model;")
    t = _one(r"^(exp\(cNR\)=[^;\n]*)-taxn-TAUNR;", lambda m: m.group(1) + "-(taxn-(1-LAMZ)*dtx)-TAUNR;", t, "N1")
    t = before_end("model", nl.join([
        "dbg=RHO_B*exp(R(-1))/exp(pi)*dbg(-1)/exp(a(-1))+zf*exp(steady_state(pY))*exp(steady_state(y));",
        "dtx=exp(R(-1))/exp(pi)*dbg(-1)/exp(a(-1))-dbg;", ""]), t)
    t = before_end("steady_state_model", nl.join(["dbg=0;", "dtx=0;", ""]), t)
    return t


def write_incidence_model(name, lamz):
    """Writes WORK/<name>_lamz<value>.mod and returns its path (generated; not shipped)."""
    from common import model_file
    WORK.mkdir(parents=True, exist_ok=True)
    t = model_file(name).read_text(encoding="ascii")
    path = WORK / f"{name}_lamz{str(lamz).replace('.', 'p')}.mod"
    path.write_text(incidence_text(t, lamz), encoding="ascii")
    return path
