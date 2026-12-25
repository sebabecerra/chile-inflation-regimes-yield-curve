"""Paso 1b: candidatas externas desde FRED (sin token).

VIXCLS   : índice VIX, diario (CBOE, vía FRED)
FEDFUNDS : tasa efectiva de fondos federales, mensual

Salidas: datos/fred_VIXCLS.csv, datos/fred_FEDFUNDS.csv
"""
import io
import urllib.request

import pandas as pd

from comun import DATOS

for serie in ["VIXCLS", "FEDFUNDS"]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={serie}"
    with urllib.request.urlopen(url, timeout=60) as r:
        df = pd.read_csv(io.BytesIO(r.read()))
    df.to_csv(DATOS / f"fred_{serie}.csv", index=False)
    print(serie, len(df), "obs,", df.iloc[0, 0], "a", df.iloc[-1, 0])
