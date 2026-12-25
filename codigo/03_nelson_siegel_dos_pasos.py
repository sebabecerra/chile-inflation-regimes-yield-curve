"""Paso 3: modelo en dos pasos (descriptivo, previo al Kalman).

1. Ajusta Nelson–Siegel mes a mes a la curva UF (bloque real) y a la
   compensación inflacionaria nominal − UF (bloque inflación).
2. VAR(1) sobre los 6 factores; covarianza constante de los shocks.
3. Composición del riesgo a 10 años: participación real vs inflación (s_k).
4. Ventanas móviles de 36 meses.

Entrada : datos/zero_curves_monthly.csv
Salidas : datos/ns_factors_monthly.csv, datos/rolling_36m.csv, datos/resultados_dos_pasos.txt
"""
import numpy as np
import pandas as pd

from comun import DATOS, PLAZOS_UF, cargas_ns, leer_ceros

zN, zU = leer_ceros()
tau = np.array(PLAZOS_UF, float)
BE = zN[PLAZOS_UF] - zU                       # compensación inflacionaria
salida = []


def sse(Y, lam):
    X = cargas_ns(tau, lam)
    B = np.linalg.lstsq(X, Y.T, rcond=None)[0]
    return ((Y.T - X @ B) ** 2).sum()


# 1. decaimiento por grilla (mínimo error cuadrático total)
grilla = np.round(np.arange(0.10, 3.001, 0.02), 2)
lamR = grilla[np.argmin([sse(zU.values, l) for l in grilla])]
lamP = grilla[np.argmin([sse(BE.values, l) for l in grilla])]
salida.append(f"Decaimiento: real {lamR:.3f}, inflación {lamP:.3f} (por año)")

XR, XP = cargas_ns(tau, lamR), cargas_ns(tau, lamP)
FR = np.linalg.lstsq(XR, zU.values.T, rcond=None)[0].T
FP = np.linalg.lstsq(XP, BE.values.T, rcond=None)[0].T
F = pd.DataFrame(np.hstack([FR, FP]), index=zN.index,
                 columns=["L_R", "S_R", "C_R", "L_pi", "S_pi", "C_pi"])
F.index.name = "date"
F.to_csv(DATOS / "ns_factors_monthly.csv")
rmse = np.sqrt(((zU.values - FR @ XR.T) ** 2).mean(0)) * 100
salida.append("RMSE ajuste UF (pb): " + ", ".join(f"{t}a {r:.1f}" for t, r in zip(PLAZOS_UF, rmse)))

# 2. VAR(1) en desviaciones de la media
Xc = F.values - F.values.mean(0)
Phi = np.linalg.lstsq(Xc[:-1], Xc[1:], rcond=None)[0].T
E = Xc[1:] - Xc[:-1] @ Phi.T
Om = np.cov(E.T)
salida.append("AR(1) propios: " + ", ".join(f"{c} {v:.3f}" for c, v in zip(F.columns, np.diag(Phi))))
salida.append(f"Máx |autovalor| de Phi: {np.abs(np.linalg.eigvals(Phi)).max():.3f}")

# 3. composición del riesgo a 10 años (tasa nominal = real + compensación)
b = np.r_[cargas_ns(10.0, lamR)[0], cargas_ns(10.0, lamP)[0]]
bR, bP = np.r_[b[:3], 0, 0, 0], np.r_[0, 0, 0, b[3:]]


def composicion(O):
    v = b @ O @ b
    return v * 1e4, bR @ O @ b / v, bP @ O @ b / v   # varianza en pb², s_real, s_infl


v, sR, sP = composicion(Om)
salida.append(f"Varianza 10a a un paso {v:.0f} pb²: real {sR:.2f}, inflación {sP:.2f}")
fechas = F.index[1:]
for a, z in [("2008", "2019"), ("2020", "2026")]:
    sel = (fechas.year >= int(a)) & (fechas.year <= int(z))
    v, sR, sP = composicion(np.cov(E[sel].T))
    salida.append(f"  {a}-{z}: {v:.0f} pb², real {sR:.2f}, inflación {sP:.2f}")

# 4. ventanas móviles de 36 meses (Phi de muestra completa)
W = 36
rol = []
for i in range(W, len(E) + 1):
    v, sR, sP = composicion(np.cov(E[i - W:i].T))
    rol.append((fechas[i - 1], v, sR, sP))
rol = pd.DataFrame(rol, columns=["date", "var_10y_bp2", "share_real", "share_infl"]).set_index("date")
rol.to_csv(DATOS / "rolling_36m.csv")
salida.append("Móvil 36m: participación inflación min %.2f (%s), máx %.2f (%s), mediana %.2f"
              % (rol.share_infl.min(), f"{rol.share_infl.idxmin():%Y-%m}", rol.share_infl.max(),
                 f"{rol.share_infl.idxmax():%Y-%m}", rol.share_infl.median()))
salida.append("Móvil 36m: varianza min %.0f pb² (%s), máx %.0f pb² (%s); corr(participación, varianza) %.2f"
              % (rol.var_10y_bp2.min(), f"{rol.var_10y_bp2.idxmin():%Y-%m}", rol.var_10y_bp2.max(),
                 f"{rol.var_10y_bp2.idxmax():%Y-%m}", rol.corr().loc["share_infl", "var_10y_bp2"]))

texto = "\n".join(salida)
(DATOS / "resultados_dos_pasos.txt").write_text(texto + "\n", encoding="utf-8")
print(texto)
