"""Observables that the package does not ship, downloaded at run time from public endpoints that need no key.

- xi_obs, sovereign spread (EMBI Chile): BCRP statistics API, series PD38581XD (daily), quarterly mean. Source: BCRP. The spread values
  are not redistributed in this package.
- Rstar_obs, foreign interest rate: FRED series IR3TIB01USM156N (US three-month interbank rate, OECD). FRED.
- pCostar_obs, copper price relative to the foreign price index: World Bank Pink Sheet, monthly refined copper price (nominal US
  dollars per metric tonne), quarterly mean, divided by the foreign price index of the shipped data. World Bank.

Downloads are cached under output/online/ (ignored by git). If an endpoint cannot be reached, the observable is reported as missing
and the likelihood programs say so (run_all.py reports them as SKIPPED).

Run: python code/online_data.py   (prints the observables it can build)
"""
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "output" / "online"
SAMPLE = ("2001Q3", "2019Q4")
MONTHS = {"Ene": 1, "Feb": 2, "Mar": 3, "Abr": 4, "May": 5, "Jun": 6, "Jul": 7, "Ago": 8, "Set": 9, "Sep": 9, "Oct": 10,
          "Nov": 11, "Dic": 12}
BCRP = "https://estadisticas.bcrp.gob.pe/estadisticas/series/api/{code}/json/1999-01-01/{last}"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
WB_PINK = "https://thedocs.worldbank.org/en/doc/18675f1d1639c7a34d463f59263ba0a2-0050012025/related/CMO-Historical-Data-Monthly.xlsx"


def _cached(url: str, name: str, suffix: str) -> Path:
    """Path of a downloaded file, downloaded once into the cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.{suffix}"
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "replication-package/1.0"})
        with urllib.request.urlopen(request, timeout=300) as r:
            path.write_bytes(r.read())
    return path


def bcrp_daily(code: str, last: str) -> pd.Series:
    text = _cached(BCRP.format(code=code, last=last), f"bcrp_{code}", "json").read_text(encoding="utf-8")
    out = {}
    for p in json.loads(text)["periods"]:
        d, m, y = p["name"].split(".")
        v = p["values"][0]
        if v in ("n.d.", "", None):
            continue
        y = int(y)
        y += 1900 if y >= 90 else 2000
        out[pd.Timestamp(y, MONTHS[m], int(d))] = float(v)
    return pd.Series(out, dtype=float).sort_index()


def fred(sid: str) -> pd.Series:
    text = _cached(FRED.format(sid=sid), f"fred_{sid}", "csv").read_text(encoding="utf-8")
    d = pd.read_csv(io.StringIO(text), index_col=0, parse_dates=True, na_values=["."])
    return d.iloc[:, 0].dropna()


def world_bank_copper() -> pd.Series:
    """Monthly refined copper price (USD per tonne) from the World Bank Pink Sheet workbook, Monthly Prices sheet."""
    import openpyxl
    path = _cached(WB_PINK, "worldbank_pink_monthly", "xlsx")
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)["Monthly Prices"]
    rows = ws.iter_rows(values_only=True)
    header = None
    out = {}
    for row in rows:
        if header is None:
            if row and any(isinstance(c, str) and c.strip() == "Copper" for c in row):
                header = row.index(next(c for c in row if isinstance(c, str) and c.strip() == "Copper"))
            continue
        key = row[0]
        if not (isinstance(key, str) and len(key) == 7 and key[4] == "M"):
            continue
        v = row[header]
        if isinstance(v, (int, float)):
            out[pd.Period(f"{key[:4]}-{key[5:]}", freq="M")] = float(v)
    if header is None:
        raise ValueError("no copper column in the World Bank workbook")
    return pd.Series(out, dtype=float).sort_index()


def quarterly(s: pd.Series) -> pd.Series:
    """Quarterly average; monthly series only in quarters with all three months."""
    if isinstance(s.index, pd.PeriodIndex):
        q = s.groupby(s.index.asfreq("Q")).mean()
        counts = s.groupby(s.index.asfreq("Q")).count()
        return q[counts == 3]
    counts = s.groupby(s.index.to_period("Q")).count()
    means = s.groupby(s.index.to_period("Q")).mean()
    monthly = 27 < s.index.to_series().diff().dt.days.median() < 32
    return means[counts == 3] if monthly else means


def demean(s: pd.Series) -> pd.Series:
    return s - s.mean()


def sample_index():
    return pd.period_range(*SAMPLE, freq="Q")


def xi_obs() -> pd.Series:
    """EMBI Chile spread in quarterly log percent (before demeaning, as the estimation data)."""
    q = quarterly(bcrp_daily("PD38581XD", "2019-12-31"))
    return (100 * np.log((1 + q / 10000) ** 0.25)).reindex(sample_index())


def rstar_obs() -> pd.Series:
    """US three-month interbank rate in quarterly log percent (before demeaning). Substitute for the private LIBOR splice."""
    r = quarterly(fred("IR3TIB01USM156N"))
    return (100 * np.log((1 + r / 100) ** 0.25)).reindex(sample_index())


def pcostar_obs(foreign_prices: pd.Series) -> pd.Series:
    """Log copper price relative to the foreign price index, in percent (before demeaning). The copper series is the
    World Bank one, not the LME series of the private pipeline (a documented substitution)."""
    copper = quarterly(world_bank_copper())
    rel = copper.reindex(sample_index()) / foreign_prices.reindex(sample_index())
    return 100 * np.log(rel)


def observables_online(foreign_prices: pd.Series) -> pd.DataFrame:
    """Pre-demeaning values of the observables that come from the network, one column each; a column is missing when its
    download fails (the reason is printed)."""
    cols = {}
    for name, build in (("xi_obs", xi_obs), ("Rstar_obs", rstar_obs), ("pCostar_obs", lambda: pcostar_obs(foreign_prices))):
        try:
            cols[name] = build()
        except (OSError, ValueError, KeyError) as err:
            print(f"{name}: not downloaded ({err.__class__.__name__}: {err})", flush=True)
    return pd.DataFrame(cols, index=sample_index().astype(str))


def main() -> int:
    shipped = pd.read_csv(ROOT / "data" / "shipped" / "observables_ine_bcch.csv", index_col=0)
    fp = pd.Series(shipped["foreign_prices"].to_numpy(float), index=pd.PeriodIndex(shipped.index, freq="Q"))
    d = observables_online(fp)
    for c in d.columns:
        print(f"{c}: {int(d[c].notna().sum())} quarters, mean {float(d[c].mean()):.6f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
