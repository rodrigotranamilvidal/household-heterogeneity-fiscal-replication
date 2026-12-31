# User inputs

Optional. Without these, `run_all.py` reports the likelihood outputs as skipped. Everything else runs with no input.

## `observables_user.csv`

One CSV file in this folder with the quarterly series that the package does not ship. Layout:

- first column `period`, quarters as `2001Q3` … `2019Q4` (74 rows, no gaps);
- the columns named below, in the levels of the estimation data (the same definitions as the project's data pipeline);
- `unemp_rate_sa` (seasonally adjusted unemployment rate, per cent) only if `hn_obs` is supplied.

| Column | Series |
|---|---|
| `xi_obs` | Sovereign spread, EMBI Chile (quarterly) |
| `Rstar_obs` | Foreign interest rate (see `data/SOURCES.md`) |
| `pistar_obs` | Foreign price index inflation input (partner aggregate, as in the project's pipeline) |
| `ystar_obs` | Partner GDP |
| `pCostar_obs` | Copper price, deflated by the foreign price index |
| `hn_obs` | Hours net of employment (quarterly, as in the project's pipeline) |
| `gam_W_obs` | Growth of the real wage index |
| `fbal_obs` | Government balance, per cent of quarterly GDP |
| `u_obs` | Unemployment rate, seasonally adjusted (needed by the search models) |
| `unemp_rate_sa` | Unemployment rate, per cent (only with `hn_obs`; same series as `u_obs` before demeaning) |

The columns already in `data/shipped/observables_bcch.csv` are not needed here; if a column is given in both places, the shipped one is used.

The likelihood outputs need all 16 observables of the models. A partial set is not used: the program stops and lists what is missing.
Sources of the series are listed in `data/SOURCES.md`.
