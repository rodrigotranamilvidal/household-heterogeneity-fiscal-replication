"""Paths, model names and parameter points shared by the programs. Run everything from the repository root (run_all.py does)."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
PARAMS_FILE = ROOT / "parameters" / "point_parameters.csv"
SHIPPED_DATA = ROOT / "data" / "shipped" / "observables_bcch.csv"
SHIPPED_INE_BCCH = ROOT / "data" / "shipped" / "observables_ine_bcch.csv"
USER_DATA = ROOT / "user_inputs" / "observables_user.csv"
OUT = ROOT / "output"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
WORK = OUT / "intermediate"

MARKETS = ["flex", "calvo", "search"]
STRUCTURES = ["rank", "tank", "hank"]
MODELS = [f"{s}_{m}" for m in MARKETS for s in STRUCTURES]
# Models left out of the default run. The Python solution of the HANK does not reproduce the Dynare responses stored by the paper
# (impact consumption of the flexible HANK differs by 0.28 points; the Python solver was never checked against the HANK), and the
# HANK search has no steady state at its point (residual of order 10). See README.md, "Left out".
EXCLUDED = {  # models the Python solver is not validated for (the HANK responses come from MATLAB, see fiscal_responses.py)
    "hank_search": "Python solution of the HANK not validated; no steady state at the point (residual of order 10)",
}

# Estimation-sample observables of the model files that are NOT shipped (see data/SOURCES.md and user_inputs/README.md).
NOT_SHIPPED = ["fbal_obs"]  # downloaded at run time (xi_obs, Rstar_obs, pCostar_obs) or shipped (the rest): see data/SOURCES.md
TREND = ("pCoyCo_obs", "g_obs", "ystar_obs")


def model_file(name):
    return MODELS_DIR / f"{name}.mod"


def load_point():
    """{model: {parameter name: value}} from parameters/point_parameters.csv (the values written by hand)."""
    out = {}
    with open(PARAMS_FILE, newline="", encoding="ascii") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["model"], {})[row["parameter"]] = float(row["value"])
    return out


def ensure_dirs():
    for d in (TABLES, FIGURES, WORK):
        d.mkdir(parents=True, exist_ok=True)
