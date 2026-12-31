# Who Pays for Fiscal Shocks? Household Heterogeneity and Model Comparison in a Small Open Economy

Replication package for the tables and figures of the paper. The package solves the models at the parameter values reported in the
paper and reproduces the outputs that depend only on those values. Outputs that depend on posterior draws, on the posterior mode or on
the observables that cannot be redistributed are either behind the optional `--estimate` flag or require inputs you supply. The list of
what is left out is below.

## Quick start

```
pip install -r requirements.txt
python run_all.py
```

The RANK and TANK steps need only Python and no network access. The HANK steps (flexible, Calvo and search wages) also need MATLAB with
Dynare 7.2: `matlab` on the PATH (or the program named in `MATLAB_BIN`), and the folder of Dynare in the environment variable
`DYNARE_HOME`. They need the Python package `numba` (in `requirements.txt`). A step whose tool is missing is reported as SKIPPED.
The complete run was tested with Python 3.12 (numba 0.68.1), MATLAB R2026b and Dynare 7.2, and takes about 3 to 15 minutes, depending on the machine.

Outputs appear in `output/` (ignored by git):

- `output/tables/parameters_by_model.csv`: the point parameters of every model.
- `output/tables/fiscal_responses.csv` and `output/figures/fiscal_shock.pdf`: responses to the fiscal shock (1 percent of quarterly GDP,
  debt-financed lump-sum tax cut) of the RANK, TANK and HANK models (flexible, Calvo and search wages) at their point parameters, 20 quarters.
- `output/tables/hank_flex_responses.csv`, `hank_calvo_responses.csv` and `hank_search_responses.csv`: all observables of each HANK, 20 quarters, to the
  fiscal shock (1 percent of quarterly GDP) and to the monetary shock (one standard deviation).
- `output/tables/incidence_responses.csv`: largest non-fiscal response to the fiscal shock of the TANK for each value of the incidence
  parameter LAMZ on the grid 0 to 1.5. The checks (LAMZ = 0 gives no non-fiscal response; the response is LAMZ times the baseline) are run.
- `output/tables/likelihood_profile.csv`: log likelihood of the RANK and of the TANK along the LAMZ grid, by wage market. Written only if the
  estimation-sample observables are supplied (see `user_inputs/README.md`). Without them the run reports this step as SKIPPED.

`python run_all.py` returns 0 when every program that can run has passed its checks, and reports the skipped steps in its summary.

## What the package reproduces and what it does not

Main-text items of the paper, by what they depend on:

| Paper item | Depends on | In this package |
|---|---|---|
| Fiscal responses of RANK, TANK and HANK (flexible, Calvo and search wages), figure | Model and point parameters | Yes: `fiscal_shock.pdf`. Bands are not included (they need draws). |
| Responses of the HANK (flexible, Calvo and search wages) to the fiscal and monetary shocks | Model and point parameters | Yes: `hank_*_responses.csv` (MATLAB and Dynare). |
| Incidence grid (LAMZ), non-fiscal responses | Model and point parameters | Yes: `incidence_responses.csv`, with the checks. |
| Likelihood comparison at fixed incidence (LAMZ profile of RANK and TANK) | Model, point, and the observables | Code included, needs the observables you supply (`likelihood_profile.py`). |
| Calibration (parameter values) | Point parameters | Partly: `parameters_by_model.csv` lists the values. The typeset calibration table with its moment targets is not included. |
| Variance decomposition of the Calvo likelihood, quarter by quarter | Data and two modes | Not included. |
| Responses with bands, answers table and figure | Posterior draws | Not included. Only with `--estimate` would the draws exist, and the tables are not built. |
| Posterior tables, density estimators, chains, convergence | Posterior draws | Not included. |
| Mode gaps, share of households without wealth at the mode | Posterior modes | Not included. |
| Predictive checks, fit to moments, forecasts, balance and gap figures | Data, draws or modes | Not included. |
| Model equations (appendix) | None | The model files are in `models/`, without comments. |

## Method

- **Models.** `models/*.mod` are the nine model files of the paper, written in Dynare syntax. Comments are removed. All of them are used in
  the default run: the RANK and TANK models directly by the Python solver, and the HANK models through MATLAB and Dynare.
- **HANK** (`code/hank/`, MATLAB and Python). The household block is computed in Python (`household.py`, `household_block.py`): the
  income process, the share of households without wealth and the discount factor are the values in `parameters/hank_calibration.csv`, and
  the Jacobians are computed by the fake-news algorithm. The aggregate steady state is solved by Dynare (`hank_steady_state.m`), and the
  responses by the sequence-space solution (`hank_responses.m`, `hank_solve.m`, `reduced_structure.m`) at the posterior means of
  `parameters/hank_point.csv`. The search HANK adds the household with search and matching (`household_sam.py`,
  `household_search_block.py`); its aggregate steady state starts from the RANK with search wages at its mode, written by hand in
  `parameters/rank_search_mode.csv`, because the steady state depends on those estimated parameters. Nothing is estimated and no draw is used.
- **Solution** (`code/solver.py`). The first-order solution of each file is computed in Python: derivatives by complex step, the
  linear system solved by ordered QZ, with the Blanchard-Kahn count checked. The solution is unique only for an active policy rule; a
  passive rule is refused, and this is tested.
- **Likelihood** (`code/likelihood.py`). For a stationary linear model, the covariance of the stacked sample is built from the responses
  to the shocks and the measurement-error variances; the log density is evaluated with a Cholesky factorization. This is the exact
  Gaussian likelihood of the sample, the same quantity a Kalman filter computes recursively. It is not an approximation.
- **Incidence** (`code/incidence.py`). The parameter LAMZ is the tax paid by households without wealth in response to the fiscal shock,
  relative to the equal lump sum; LAMZ = 1 is the baseline model.
- **Parameters** (`parameters/point_parameters.csv`). The point values are the posterior means reported in the paper, written by hand with
  full precision. They are points, not estimates produced by this package, and no chain, draw or mode file is included.

Validation against the paper, at the point parameters (`python run_all.py` runs the first group of checks):

- Responses to the fiscal shock of the RANK and TANK models agree with the paper's stored responses to an absolute difference below 1e-9.
- HANK, flexible and Calvo wages: the responses of all observables to the fiscal shock and to the monetary shock agree with the paper's
  stored responses: the largest absolute difference is 2.7e-4 (flexible) and 2.6e-4 (Calvo), on responses whose largest value is 11.6, that
  is a relative difference of 2.4e-5 and 2.2e-5. The residual comes from the household Jacobians, which differ by up to 0.3 percent in
  some entries; it was not traced to one cause.
  Search HANK: the largest absolute difference is 4.3e-4 on the same scale (relative 3.7e-5), with the same residual source.
  The HANK rows are checked against the stored responses only at development time, not by `run_all.py`.
- Log likelihood of the RANK, flexible wages: −1994.4814328137 (paper: −1994.4814328137618).
- Log likelihood of the TANK, flexible wages, LAMZ = 1: −1996.0975448728 (paper: −1996.0975448728348).
- Log likelihood of the TANK, flexible wages, LAMZ = 0: −1991.9712892506 (paper: −1991.9712892505722).
- The whole profile (LAMZ grid 0 to 1.5) of the RANK and TANK agrees with the paper's profile for the flexible, Calvo and search wages to
  within 5e-7 (the output file rounds to six decimals). This was checked during development with the estimation data, which are not shipped,
  so `likelihood_profile.py` runs for you only when you supply them.

## Optional: `--estimate`

`python run_all.py --estimate` runs `code/estimate.py`: a random-walk Metropolis-Hastings sampler on the log posterior (the likelihood
above plus the priors written in each model file), started at the point parameters. Chains go to `output/estimate/`.

**This option is not tested beyond a smoke run.** A 40-draw run of the RANK and TANK (flexible wages) completed; the acceptance rate was
0.03 and 0.00, so the proposal scale is not tuned. The default number of draws is short, and no convergence diagnostic is computed. It needs the observables you supply. It does not produce the paper's bands, posterior tables or
any figure from the draws. Chains are not shipped.

## Run-time downloads (not yet used by the likelihood)

`code/online_data.py` downloads, without any key, two of the series that the package does not ship and builds them as the estimation
data do: the sovereign spread `xi_obs` (BCRP statistics API, EMBI Chile, quarterly mean of the daily series) and the foreign rate
`Rstar_obs` (FRED, US three-month interbank rate). The downloads are cached in `output/online/`, which git ignores.
Checked during development against the project's estimation data for 2001Q3–2019Q4: `xi_obs` agrees to 1.2e-6 at most; `Rstar_obs`
differs by 0.014 on average (0.18 at most), because the private series splices a three-month LIBOR (until 2014Q2) that is not available
from the allowed sources. The likelihood programs do not use these downloads yet: the other observables are still missing (see Left out).

## Left out

- **Likelihood and variance decomposition by default.** Not yet: the likelihood needs all 16 observables. The downloads above cover
  two; the foreign price index, the partner GDP and the copper price (BCCh in the project's pipeline), the wage index and the
  consumer price index (BCCh), the hours worked (BCCh and INE), the unemployment rate (INE) and the fiscal balance (DIPRES) are not
  yet built from the allowed sources. Until then `likelihood_profile.py` reports the missing observables as SKIPPED.
- **Estimation of the HANK.** The posterior bands and the HANK chains are not reproduced; the HANK point values are the posterior means.
- **Python solution of the HANK search.** The Python solver of `code/solver.py` is not used for the HANK search model (it has no steady state at its point, a residual of order 10); its responses come from MATLAB as above.
- **Observables not shipped** (`data/SOURCES.md`): sovereign spread, foreign interest rate, foreign prices, partner GDP, copper price,
  hours and employment, wage index, government fiscal balance. Without them the likelihood outputs are skipped. The fiscal balance is
  also an observable of the model file, so its responses are computed, but not its likelihood.
- **Run-time download.** Downloads from official endpoints (for example the Central Bank's statistical API or the BCRP endpoint for the
  sovereign spread) are not implemented in this build. The series must be supplied in `user_inputs/`.
- **Household survey data** (EFH and its moments, CASEN extracts). Not shipped and not used.
- **Tables and figures listed in the table above** as not included.

## Data

See `data/SOURCES.md` for the source of every shipped series, the series that are not shipped and why, and the policy. The shipped
series come from the Central Bank of Chile. Borderline sources are flagged there for review.

## Requirements

Python 3.11 or later; numpy, scipy, pandas, matplotlib (`requirements.txt`); numba for the HANK household blocks. Single-threaded numerical libraries are used for the RANK and TANK; the HANK steps need MATLAB R2026b and Dynare 7.2.
