# Data: sources and policy

## Shipped: `data/shipped/observables_bcch.csv`

Quarterly observables of the estimation sample, 2001Q3 to 2019Q4 (74 quarters), in the levels of the data pipeline. The transformations of
the estimation (demeaning on the sample; a linear trend for the series marked as trended in `code/common.py`) are applied by
`code/likelihood.py`. Only series whose source is the Central Bank of Chile are shipped.

| Column | Series | Source |
|---|---|---|
| `gam_YNM_obs` | Growth of nominal non-mining GDP, deflated by the CPI | Central Bank of Chile |
| `gam_C_obs` | Growth of nominal private consumption, deflated by the CPI | Central Bank of Chile |
| `gam_I_obs` | Growth of nominal gross fixed capital formation, deflated by the CPI | Central Bank of Chile |
| `g_obs` | Government consumption, deflated by the CPI, detrended | Central Bank of Chile |
| `pCoyCo_obs` | Copper-mining GDP, deflated by the CPI, detrended (a quantity, not the copper price) | Central Bank of Chile |
| `pi_obs` | CPI inflation, seasonally adjusted | Central Bank of Chile |
| `R_obs` | Monetary policy rate, quarterly | Central Bank of Chile |
| `rer_obs` | Multilateral real exchange rate | Central Bank of Chile |

The series were downloaded from the public statistics API of the Central Bank of Chile by the data pipeline of the project; the
download itself is not part of this package. Terms of use: the Central Bank's statistical database terms, with attribution.

## Not shipped

These series are needed for the likelihood (all 16 observables of the models) and are not in this package. Each one is either a
user input (`user_inputs/README.md`) or a series that the public standard excludes from redistribution.

| Column | Series | Why not shipped |
|---|---|---|
| `xi_obs` | Sovereign spread (EMBI Chile) | JP Morgan index; licence restricts redistribution. Free public endpoint exists (BCRP) but run-time download is not implemented in this build. |
| `Rstar_obs` | Foreign interest rate (3-month USD LIBOR until 2014Q2; OECD interbank rate afterwards) | Source outside the allowed list (FRED, OECD). |
| `pistar_obs` | Foreign prices | Partner aggregate. |
| `ystar_obs` | Partner GDP | Partner aggregate. |
| `pCostar_obs` | Copper price | London Metal Exchange price. |
| `hn_obs` | Hours and employment | INE source; its split needs the unemployment rate (`unemp_rate_sa`), also INE. |
| `gam_W_obs` | Growth of the real wage index | INE source (wage index, BCCh republication). Pending ruling. |
| `fbal_obs` | Government fiscal balance | DIPRES source (republished by the Central Bank). Pending ruling. |
| `u_obs` | Unemployment rate, seasonally adjusted (spliced surveys) | National statistics institute (INE) survey, republished by the Central Bank. Pending ruling. Needed by the search models. |

The public standard allows only series traceable to the Central Bank of Chile, the US federal government or the World Bank. The
classification above follows the project's data catalogue; the borderline cases (`pi_obs`, `pCoyCo_obs`, and the non-shipped `gam_W_obs`,
`fbal_obs`) are flagged for a ruling.

## Not in this package at all

Household survey microdata (EFH), the household-survey moments and the CASEN extracts are not shipped.
The calibration targets from the household survey are documented as numbers only where they appear in the paper.


## Update: shipped series and terms of use (checked 2026-12-31)

Terms checked on the institutions' pages (no bot check bypassed):
- Banco Central de Chile, API terms (https://si3.bcentral.cl/estadisticas/Principal1/Web_Services/terminos_condiciones.html): the
  statistics may be reproduced, published and adapted, "mencionando en todo momento que ella es propiedad del Banco"; adaptations must say
  that the source information belongs to the Bank. The page shows no date. The general terms page (bcentral.cl/condiciones-de-uso) was
  empty when read, so only the API terms are relied on.
- INE Chile, open-data terms (https://www.ine.gob.cl/terminos-de-uso-y-licencia-de-datos-abiertos): content under Creative Commons
  Attribution-ShareAlike 4.0 (CC BY-SA 4.0); redistribution and adaptation allowed with attribution and share-alike. No date shown.
- DIPRES (https://www.dipres.gob.cl/598/w3-article-74637.html): no reuse licence stated; the information belongs to the State. Not clear
  enough to redistribute, so no DIPRES series is shipped.
- FRED, World Bank and BCRP: downloaded at run time only, never shipped (FRED and BCRP terms not checked in this session).

Shipped: `data/shipped/observables_ine_bcch.csv`, quarterly 2001Q3–2019Q4, transformed as in the estimation data but before demeaning:
gam_W_obs (growth of the real wage index), u_obs and unemp_rate_sa (unemployment rate, per cent), hn_obs (hours from the BCCh and INE
series, detrended, plus the log employment rate; hours quarter-end convention), pistar_obs (growth of the foreign price index),
ystar_obs (log partner GDP), and foreign_prices (level, used for the copper series). Built from the project's processed levels
(read-only) and the raw hours series. Attribution: Banco Central de Chile (BCCh series, mainly the wage index, hours, foreign price index
and partner GDP) and INE (unemployment, hours by the INE survey), CC BY-SA 4.0 for the INE part.

Run-time downloads (code/online_data.py, no keys, cached in output/online/):
- xi_obs: BCRP statistics API, series PD38581XD (EMBI Chile, daily, quarterly mean). Source: BCRP / JP Morgan EMBI index. Values not
  shipped.
- Rstar_obs: FRED series IR3TIB01USM156N (US three-month interbank rate, OECD). Substitute for the private LIBOR splice.
- pCostar_obs: World Bank Pink Sheet, monthly refined copper price (USD per tonne). Substitute for the LME series of the private pipeline.

Not shipped: fbal_obs (fiscal balance; DIPRES, terms not clear). The likelihood programs need it; supply it in user_inputs/.
