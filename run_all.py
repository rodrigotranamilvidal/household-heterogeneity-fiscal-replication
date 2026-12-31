"""Runs the replication from the point parameters. Default: no estimation, no network, no inputs beyond this repository.

    python run_all.py              # solver checks, parameter table, HANK (MATLAB and Dynare), fiscal responses, incidence responses,
                                   # likelihood profile if inputs exist
    python run_all.py --estimate   # additionally, the optional random-walk sampler (not tested; see README)

A program that cannot run for lack of a tool or an input the user has not supplied is reported as SKIPPED with what it needs (exit
code 3 of that program); any other failure stops the run with a non-zero exit code. The HANK steps need MATLAB (on the PATH, or the
file named in the environment variable MATLAB_BIN), Dynare 7.2 (folder in DYNARE_HOME) and the Python package numba.
"""
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
HANK = CODE / "hank"
SKIP = 3

# (label, kind, argument, required files): kind "py" runs a Python script of code/, "matlab" runs a MATLAB call in code/hank/
DEFAULT = [
    ("solver and likelihood checks", "py", "check_solver.py", ()),
    ("parameter table", "py", "parameter_table.py", ()),
    ("HANK aggregate steady state, flexible wages (MATLAB)", "matlab", "hank_steady_state('flex')", ()),
    ("HANK aggregate steady state, Calvo wages (MATLAB)", "matlab", "hank_steady_state('calvo')", ()),
    ("HANK household block, flexible wages (Python, needs numba)", "hankpy", "household_block.py flex",
     ("numba", "output/hank/aggregate_flex.mat")),
    ("HANK household block, Calvo wages (Python, needs numba)", "hankpy", "household_block.py calvo",
     ("numba", "output/hank/aggregate_calvo.mat")),
    ("HANK responses, flexible wages (MATLAB)", "matlab", "hank_responses('flex', 600)", ("output/hank/household_flex.mat",)),
    ("HANK responses, Calvo wages (MATLAB)", "matlab", "hank_responses('calvo', 600)", ("output/hank/household_calvo.mat",)),
    ("HANK aggregate steady state, search wages (MATLAB)", "matlab", "hank_steady_state('search')", ()),
    ("HANK household block, search wages (Python, needs numba)", "hankpy", "household_search_block.py",
     ("numba", "output/hank/aggregate_search.mat")),
    ("HANK responses, search wages (MATLAB)", "matlab", "hank_responses('search', 600)", ("output/hank/household_search.mat",)),
    ("fiscal responses (figure and table)", "py", "fiscal_responses.py", ()),
    ("incidence responses (LAMZ grid, no data)", "py", "incidence_responses.py", ()),
    ("likelihood profile (needs user inputs)", "py", "likelihood_profile.py", ()),
]
ESTIMATE = [("optional sampler (not tested)", "py", "estimate.py", ())]


def matlab_command():
    exe = os.environ.get("MATLAB_BIN") or shutil.which("matlab")
    if not exe:
        return None, "MATLAB not found: put matlab on the PATH or set MATLAB_BIN"
    if not os.environ.get("DYNARE_HOME"):
        return None, "DYNARE_HOME is not set (folder of Dynare 7.2)"
    return exe, None


def run_step(label, kind, arg, needs, extra=()):
    print(f"\n=== {label}: {arg}", flush=True)
    if kind == "py":
        script, *args = arg.split()
        cmd, cwd = [sys.executable, "-B", str(CODE / script), *args, *extra], ROOT
    elif kind == "hankpy":
        if importlib.util.find_spec("numba") is None:
            print("SKIPPED: the package numba is not installed (pip install numba)", flush=True)
            return SKIP
        script, *args = arg.split()
        cmd, cwd = [sys.executable, "-B", str(HANK / script), *args, *extra], ROOT
    else:  # matlab
        exe, why = matlab_command()
        if exe is None:
            print(f"SKIPPED: {why}", flush=True)
            return SKIP
        call = f"cd('{HANK.as_posix()}'); {arg}; exit"
        cmd, cwd = [exe, "-batch", call], ROOT
    for f in needs:
        if f == "numba":
            continue
        if not (ROOT / f).exists():
            print(f"SKIPPED: needs {f}, produced by an earlier step that did not run", flush=True)
            return SKIP
    return subprocess.run(cmd, cwd=cwd).returncode


def main(argv):
    steps = DEFAULT + (ESTIMATE if "--estimate" in argv else [])
    status = {}
    for label, kind, arg, needs in steps:
        extra = [a for a in argv if a != "--estimate"] if arg == "estimate.py" else []
        rc = run_step(label, kind, arg, needs, extra)
        status[label] = {0: "ok", SKIP: "SKIPPED (missing input or tool, see the step above)"}.get(rc, f"FAILED (exit {rc})")
    print("\n=== summary")
    for label, s in status.items():
        print(f"{s:<50} {label}")
    failed = [label for label, s in status.items() if s.startswith("FAILED")]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
