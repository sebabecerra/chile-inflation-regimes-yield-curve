"""Paso 22: comparaciones directas entre modelos de pronóstico y condicionamiento de las cargas.

Usa datos/pronosticos_densidad.csv (paso 12). Escribe datos/pronosticos_comparaciones.csv
y datos/condicionamiento_cargas.csv. Tarda segundos.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

DATOS = Path(__file__).resolve().parent.parent / "datos"
PARES = [("garch_s", "garch_b"), ("garch_s", "regimen_escala"),
         ("garch_s", "garch_regimen"), ("regimen_bloque", "regimen_escala")]
LAM_R, LAM_PI = 0.68, 1.38
NOMINAL = np.array([0.25, 0.5, 1, 2, 3, 4, 5, 10])
UF = np.array([1.0, 2, 3, 4, 5, 10])


def newey_west(d, lags=3):
    """Media y p-valor bilateral (normal) con error estándar de Newey-West."""
    d = np.asarray(d, float)
    n, u = len(d), d - d.mean()
    s = u @ u / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n
    return d.mean(), math.erfc(abs(d.mean() / math.sqrt(s / n)) / math.sqrt(2))


def cargas(plazos, lam):
    x = lam * plazos
    a = (1 - np.exp(-x)) / x
    return np.column_stack([np.ones_like(x), a, a - np.exp(-x)])


dens = pd.read_csv(DATOS / "pronosticos_densidad.csv")
filas = []
for medida in ("logscore_16", "logscore_10a"):
    p = dens.pivot(index="fecha", columns="modelo", values=medida)
    for a, b in PARES:
        dif, pv = newey_west(p[a] - p[b])
        filas.append({"medida": medida, "modelo_a": a, "modelo_b": b, "meses": len(p),
                      "diferencia": dif, "p": pv})
comp = pd.DataFrame(filas)
comp.to_csv(DATOS / "pronosticos_comparaciones.csv", index=False)

nr, ur = cargas(NOMINAL, LAM_R), cargas(UF, LAM_R)
conjunta = np.block([[ur, np.zeros((len(UF), 3))], [nr, cargas(NOMINAL, LAM_PI)]])
cond = pd.DataFrame({"matriz": ["nominal, lam_R", "UF, lam_R", "conjunta"],
                     "condicion": [np.linalg.cond(m) for m in (nr, ur, conjunta)]})
cond.to_csv(DATOS / "condicionamiento_cargas.csv", index=False)
print(comp.round(3).to_string(index=False), cond.round(1).to_string(index=False), sep="\n\n")
