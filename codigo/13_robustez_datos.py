"""Paso 13 (Hito 4): robustez con datos alternativos, reestimando todo el modelo.

Casos:
  base         : curvas cero con promedios mensuales (referencia)
  fin_de_mes   : curvas cero con la última cotización de cada mes
  tasas_par    : tasas SPC par (promedio mensual) en vez de curvas cero
  sin_retiros  : excluye las tasas de jul-2020 a jun-2021 (retiros de fondos de pensiones);
                 el filtro de Kalman las trata como faltantes y la búsqueda no usa esas innovaciones

En cada caso: modelo ancla3 completo reestimado, búsqueda de candidato y umbral
(6 candidatos, estimador rápido), y en el split elegido covarianzas de escala y de
escala por bloque por MV de Kalman (medición fija), con LR y Δs a 2, 5 y 10 años.

Uso: python 13_robustez_datos.py
Salida: datos/robustez_datos.csv
"""
import importlib.util
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import modelo as md
from comun import CODIGO, DATOS, candidatos, leer_bcch, panel_mensual

_spec = importlib.util.spec_from_file_location("curvas", CODIGO / "02_curvas_cero.py")
curvas = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(curvas)

P_FULL = md.parametros_ancla3()
ZC = candidatos().reindex(md.IDX)
RETIROS = (md.IDX >= "2020-07-01") & (md.IDX <= "2021-06-30")


def datos(caso):
    Y = md.Y_OBS.copy()
    if caso == "fin_de_mes":
        m = leer_bcch().resample("ME").last().reindex(md.IDX)
        z = curvas.curvas_cero(m).reindex(md.IDX)
        Y[:, :6] = z[[f"uf_{float(t):.1f}y" for t in md.TU]].values
        Y[:, 6:14] = z[[f"nominal_{t}y" if t < 1 else f"nominal_{float(t):.1f}y" for t in md.TN]].values
    elif caso == "tasas_par":
        m = panel_mensual().reindex(md.IDX)
        Y[:, :6] = m[[curvas.UF_COLS[t] for t in md.TU]].values
        Y[:, 6:14] = m[[curvas.NOM_COLS[t] for t in md.TN]].values
    elif caso == "sin_retiros":
        Y[RETIROS, :14] = np.nan
    return Y


def caso(nombre):
    t0 = time.time()
    Y = datos(nombre)

    def f(p):
        try:
            mu, Phi, Om, H, Z, c = md.desempacar(p)
            return -md.kalman(mu, Phi, Om, Om, H, Z, c, Y)
        except np.linalg.LinAlgError:
            return 1e10
    r = minimize(f, P_FULL, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 400000})
    mu, Phi, Om, H, Z, c = md.desempacar(r.x)
    _, (_, xsm) = md.kalman(mu, Phi, Om, Om, H, Z, c, Y, suavizar=True)
    E = md.innovaciones(xsm, mu, Phi)
    Zc = ZC.iloc[1:].reset_index(drop=True)
    usar = np.ones(len(E), bool)
    if nombre == "sin_retiros":                     # innovaciones de meses excluidos y del mes siguiente
        excl = RETIROS[1:] | np.r_[False, RETIROS[1:-1]]
        usar = ~excl
    b = md.buscar_umbral(E[usar], Zc[usar].reset_index(drop=True), spec="bloque")
    tab = b["tabla"]; m = tab.loc[tab.bic.idxmin()]
    S_inn = (Zc[m.candidato].values > m.umbral).astype(int)
    S = np.r_[0, S_inn]

    def negll(th, modo):
        try:
            O0 = md.chol_a_cov(th[:md.NCOV0])
            return -md.kalman(mu, Phi, O0, md.omega1(O0, modo, th[md.NCOV0:]), H, Z, c, Y, S=S)
        except np.linalg.LinAlgError:
            return 1e10
    c0 = md.cov_a_chol(Om)
    re_ = minimize(negll, np.r_[c0, np.log(4.0)], args=("escala",), method="L-BFGS-B")
    rb = minimize(negll, np.r_[c0, np.log(2.0), np.log(2.0)], args=("bloque",), method="L-BFGS-B")
    O0 = md.chol_a_cov(rb.x[:md.NCOV0]); O1 = md.omega1(O0, "bloque", rb.x[md.NCOV0:])
    fila = {"caso": nombre, "loglik_base": -r.fun, "split": b["split"], "candidato": m.candidato,
            "umbral": m.umbral, "meses_r1": int(S_inn[usar].sum()), "meses": int(usar.sum()),
            "lr_comp_kalman": 2 * (re_.fun - rb.fun),          # 2 (ll_bloque − ll_escala)
            "razon_var_10a": md.composicion(O1, 10)[0] / md.composicion(O0, 10)[0],
            "segundos": time.time() - t0}
    for t in (2, 5, 10):
        fila[f"ds{t}"] = md.composicion(O1, t)[2] - md.composicion(O0, t)[2]
    return fila


if __name__ == "__main__":
    casos = ["base", "fin_de_mes", "tasas_par", "sin_retiros"]
    with Pool(min(4, os.cpu_count())) as pool:
        res = pd.DataFrame(pool.map(caso, casos, chunksize=1))
    res.to_csv(DATOS / "robustez_datos.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
