"""Funciones y rutas comunes del proyecto (curva de rendimiento Chile).

Todas las rutas son relativas a la carpeta Proyecto1, así que los scripts
funcionan en cualquier computador donde esté la carpeta de Dropbox.
"""
from pathlib import Path

import numpy as np
import pandas as pd

CODIGO = Path(__file__).resolve().parent
PROY = CODIGO.parent
DATOS = PROY / "datos"
FIGS = PROY / "paper" / "figures"
DATOS.mkdir(exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

# Muestra
INICIO = "2008-01-01"   # desde aquí existe la tasa nominal a 1 año (360 días)
FIN = "2026-11-30"      # último mes completo de la descarga

# Plazos usados (años)
PLAZOS = [0.25, 0.5, 1, 2, 3, 4, 5, 7, 10]
PLAZOS_UF = [1, 2, 3, 4, 5, 7, 10]

# Parámetros de decaimiento Nelson–Siegel (elegidos por grilla en 02)
LAM_R, LAM_PI = 0.680, 1.380

# Meta de inflación del Banco Central de Chile
PI_META = 3.0


def cargas_ns(tau, lam):
    """Cargas Nelson–Siegel (nivel, pendiente, curvatura) para plazos tau (años)."""
    tau = np.atleast_1d(np.asarray(tau, float))
    x = lam * tau
    f1 = (1 - np.exp(-x)) / x
    return np.column_stack([np.ones_like(tau), f1, f1 - np.exp(-x)])


def leer_bcch():
    """Lee las series diarias/mensuales descargadas con 01_descarga_bcch.ipynb."""
    archivo = DATOS / "bcch_series.csv"
    if not archivo.exists():                 # versión antigua del notebook
        archivo = CODIGO / "bcch_series.csv"
    d = pd.read_csv(archivo, parse_dates=["fecha"]).set_index("fecha")
    return d


def panel_mensual():
    """Promedios mensuales de todas las series (fin de mes), recortado a la muestra."""
    m = leer_bcch().resample("ME").mean()
    return m.loc[INICIO:FIN]


def candidatos(guardar=False, externos=True):
    """Variables candidatas para el umbral, rezagadas un mes (z_{t-1} para el mes t).

    IPC 12m (serie histórica), TPM, crecimiento anual del IMACEC (log, %),
    variación anual del precio del cobre (log, %) y, con externos=True, VIX (promedio
    mensual) y tasa Fed funds, que se descargan con 01b_descarga_fred.py.
    """
    m = leer_bcch().resample("ME").mean()
    z = pd.DataFrame({
        "ipc12": m["IPC12_HIST"],
        "tpm": m["TPM"],
        "imacec_aa": 100 * np.log(m["IMACEC"]).diff(12),
        "cobre_aa": 100 * np.log(m["COBRE"]).diff(12),
    })
    for nombre, serie in [("vix", "VIXCLS"), ("fed_funds", "FEDFUNDS")]:   # de 01b_descarga_fred.py
        archivo = DATOS / f"fred_{serie}.csv"
        if externos and not archivo.exists():
            raise FileNotFoundError(f"falta datos/{archivo.name}: correr antes 01b_descarga_fred.py")
        if externos:
            f = pd.read_csv(archivo)
            f = pd.Series(pd.to_numeric(f.iloc[:, 1], errors="coerce").values,
                          index=pd.to_datetime(f.iloc[:, 0]))
            z[nombre] = f.resample("ME").mean().reindex(z.index)
    z = z.shift(1).loc[INICIO:FIN]          # rezago de un mes
    z.index.name = "month"
    if guardar:
        z.to_csv(DATOS / "candidatos.csv")
    return z


def leer_ceros():
    """Curvas cero cupón mensuales (porcentaje, composición continua) de 02."""
    z = pd.read_csv(DATOS / "zero_curves_monthly.csv", parse_dates=["month"]).set_index("month")
    zN = z[[f"nominal_{t:.1f}y" if t >= 1 else f"nominal_{t}y" for t in PLAZOS]]
    zN.columns = PLAZOS
    zU = z[[f"uf_{float(t):.1f}y" for t in PLAZOS_UF]]
    zU.columns = PLAZOS_UF
    return zN, zU
