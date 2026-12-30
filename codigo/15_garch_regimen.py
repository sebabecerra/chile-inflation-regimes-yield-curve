"""Paso 15: ¿aporta el régimen inflacionario algo más allá de un GARCH escalar?

Misma base que 11: medición y dinámica fijas en el modelo ancla3; covarianzas por
(cuasi) máxima verosimilitud de Kalman. Todos los modelos tienen un GARCH escalar
común h_t y una covarianza que puede cambiar con el régimen:

    Σ_t = h_t D_t Ω D_t

  garch_s          D_t = I                                   (referencia, = paso 11)
  garch_escala     D_t = exp(δ S_t / 2) I                    régimen escala el riesgo total
  garch_bloque     D_t = diag(exp(δ_R S_t/2) I₃, exp(δ_π S_t/2) I₃)   régimen por bloque
  suave_escala     como garch_escala con S_t = G(π_{t−1}) = 1/(1+exp(−γ(π−c)))
  suave_bloque     como garch_bloque con la misma transición logística

S_t es el régimen elegido en 06 (IPC rezagado > umbral). garch_bloque contra
garch_escala es el test de composición después de controlar por volatilidad
persistente (1 parámetro). La transición logística anida el umbral (γ → ∞).

Uso: python 15_garch_regimen.py
Salidas: datos/garch_regimen_resultados.csv, datos/garch_regimen_params_<modelo>.npy
"""
import json
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import modelo as md
from comun import DATOS, candidatos

mu, Phi, Om_base, H, Zm, c = md.desempacar(md.parametros_ancla3())
sel = json.loads((DATOS / "regimenes_seleccion.json").read_text())
z = candidatos().reindex(md.IDX)[sel["candidato_usado"]].values      # IPC anual, rezagado 1 mes
S = np.r_[0, (z[1:] > sel["umbral"]).astype(int)].astype(float)
zf = np.nan_to_num(z, nan=np.nanmedian(z))
TH_GS = np.load(DATOS / "garch_params_garch_s.npy")                   # Ω y GARCH del paso 11
N_EXTRA = {"garch_s": 0, "garch_escala": 1, "garch_bloque": 2, "suave_escala": 3, "suave_bloque": 4}
MODELOS = list(N_EXTRA)


def pesos(modo, ex):
    """Peso del régimen en cada mes (0/1 o logístico)."""
    if modo.startswith("suave"):
        g, cc = np.exp(ex[-2]), ex[-1]
        w = 1.0 / (1.0 + np.exp(-g * (zf - cc)))
        w[0] = 0.0
        return w
    return S


def dvec(modo, ex):
    T_ = md.T_OBS
    if modo == "garch_s":
        return np.ones((T_, md.K))
    w = pesos(modo, ex)
    if modo.endswith("escala"):
        return np.repeat(np.exp(ex[0] * w / 2)[:, None], md.K, axis=1)
    dR, dP = np.exp(ex[0] * w / 2), np.exp(ex[1] * w / 2)
    return np.column_stack([dR, dR, dR, dP, dP, dP])


def negll(th, modo, Y=None):
    Y = md.Y_OBS if Y is None else Y
    try:
        O = md.chol_a_cov(th[:md.NCOV0])
        g = th[md.NCOV0:md.NCOV0 + 2]
        ex = th[md.NCOV0 + 2:]
        return -md.kalman_var(mu, Phi, O, H, Zm, c, Y, "garch_reg", theta=g, dvec=dvec(modo, ex))
    except (np.linalg.LinAlgError, FloatingPointError):
        return 1e10


def theta0(modo):
    ex = {"garch_s": [], "garch_escala": [np.log(2.0)], "garch_bloque": [np.log(2.0)] * 2,
          "suave_escala": [np.log(2.0), np.log(2.0), 4.5],
          "suave_bloque": [np.log(2.0), np.log(2.0), np.log(2.0), 4.5]}[modo]
    return np.r_[TH_GS, ex]


def ajustar(modo):
    t0 = time.time()
    r = minimize(negll, theta0(modo), args=(modo,), method="L-BFGS-B", options={"maxiter": 4000})
    return modo, -r.fun, r.x, bool(r.success), r.nit, time.time() - t0


def shares(O, ex, modo):
    """Participación real a 2, 5 y 10 años en régimen 0 y 1 (D Ω D; h se cancela)."""
    out = {}
    if modo.endswith("bloque"):
        d = np.repeat(np.exp(np.array(ex[:2]) / 2), 3)
    elif modo.endswith("escala"):
        d = np.full(md.K, np.exp(ex[0] / 2))
    else:
        d = np.ones(md.K)
    O1 = d[:, None] * O * d[None, :]
    for t in (2, 5, 10):
        a, b = md.composicion(O, t), md.composicion(O1, t)
        out[f"s_R0_{t}"], out[f"s_R1_{t}"], out[f"ds_{t}"] = a[1], b[1], b[1] - a[1]
    return out


if __name__ == "__main__":
    n = md.T_OBS
    # comprobación: con D_t = I el filtro nuevo reproduce el GARCH escalar del paso 11
    ll_chk = -negll(TH_GS, "garch_s")
    ll_11 = md.kalman_var(mu, Phi, md.chol_a_cov(TH_GS[:md.NCOV0]), H, Zm, c, md.Y_OBS, "garch_s",
                          theta=TH_GS[md.NCOV0:])
    print(f"Chequeo garch_reg con D=I: {ll_chk:.4f} vs garch_s del paso 11: {ll_11:.4f}")
    with Pool(min(len(MODELOS), os.cpu_count())) as pool:
        res = pool.map(ajustar, MODELOS)
    filas = []
    for modo, ll, th, ok, nit, seg in res:
        np.save(DATOS / f"garch_regimen_params_{modo}.npy", th)
        ex = th[md.NCOV0 + 2:]
        k = md.NCOV0 + 2 + N_EXTRA[modo] + (1 if modo in ("garch_escala", "garch_bloque") else 0)  # umbral cuenta 1
        (a, b), = md.garch_ab(th[md.NCOV0:md.NCOV0 + 2], "garch_s")
        fila = {"modelo": modo, "loglik": ll, "parametros_cov": k, "bic_relativo": -2 * ll + k * np.log(n),
                "alfa": a, "beta": b, "convergio": ok, "iteraciones": nit, "segundos": round(seg)}
        if modo != "garch_s":
            fila["mult_R"] = np.exp(ex[0])
            fila["mult_pi"] = np.exp(ex[1]) if modo.endswith("bloque") else np.exp(ex[0])
        if modo.startswith("suave"):
            fila["gamma"], fila["c_umbral"] = np.exp(ex[-2]), ex[-1]
        fila.update(shares(md.chol_a_cov(th[:md.NCOV0]), ex, modo))
        filas.append(fila)
    tab = pd.DataFrame(filas)
    L = dict(zip(tab.modelo, tab.loglik))
    tab.to_csv(DATOS / "garch_regimen_resultados.csv", index=False)
    pd.set_option("display.width", 200)
    print(tab.round(4).to_string(index=False))
    print("\nLR (mismo estimador, umbral fijo en el de 06):")
    for a_, b_, gl in [("garch_s", "garch_escala", 1), ("garch_escala", "garch_bloque", 1),
                       ("garch_s", "garch_bloque", 2), ("suave_escala", "suave_bloque", 1)]:
        print(f"  {b_} vs {a_}: LR = {2 * (L[b_] - L[a_]):.2f} ({gl} gl)")
