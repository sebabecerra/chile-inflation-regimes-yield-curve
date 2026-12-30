"""Paso 12 (Hito 3): pronósticos de densidad recursivos a un mes, enero 2016 – noviembre 2026.

Ventana expansiva desde 2008-01. Cada enero, solo con datos hasta diciembre anterior:
  * se recalibran los decaimientos Nelson–Siegel λ_R y λ_π por grilla (como en 03);
  * se construyen valores iniciales en dos pasos con esa misma ventana;
  * se reestima el modelo ancla3 completo (medición y dinámica).
Cada mes, con datos hasta el mes de origen, se reestiman las covarianzas de cada
modelo y se repite la búsqueda de candidato y umbral (6 candidatos, misma regla que
06). Ningún valor inicial ni parámetro usa información posterior al origen.

Modelos: const, ewma (λ = 0,97), garch_s, garch_b, regimen_escala, regimen_bloque,
garch_regimen (GARCH escalar × escala del régimen elegido en tiempo real; paso 15).
Métricas por mes: log score de las 16 series, log score conjunto de las tasas a 10 años
(nominal y UF), y para cada una: error, desviación estándar predicha, cobertura del
intervalo de 90% y QLIKE con el error al cuadrado como proxy de la varianza realizada
(robusto a proxies ruidosos, Patton 2011).

Uso: python 12_pronosticos.py [--desde 2016-01]
Salidas: datos/pron_ancla3_<año>.npy, datos/pronosticos_densidad.csv,
         datos/pronosticos_resumen.csv, datos/pronosticos_umbral.csv
"""
import argparse
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import multivariate_normal, norm

import modelo as md
from comun import DATOS, PLAZOS_UF, cargas_ns, candidatos, leer_ceros, panel_mensual
from reanudar import huella, mapa

Y = md.Y_OBS
IDX = md.IDX
P_FULL = md.parametros_ancla3()
ZC = candidatos().reindex(IDX)                      # ya rezagadas: ZC[t] se conoce al final de t-1
I_UF10, I_N10 = 5, 13                               # posiciones de las tasas a 10 años en Y
MODELOS = ["const", "ewma", "garch_s", "garch_b", "regimen_escala", "regimen_bloque", "garch_regimen"]
Z90 = norm.ppf(0.95)
ZN_, ZU_ = leer_ceros()
MM_ = panel_mensual().reindex(IDX)
GRILLA = np.round(np.arange(0.10, 3.001, 0.02), 2)


def th_garch_ini(modo):
    """Valores iniciales genéricos (α + β ≈ 0,9), sin usar estimaciones de muestra completa."""
    return np.array([np.log(0.9 / 0.099), np.log(0.1 / 0.9)] * (md.NGARCH.get(modo, 2) // 2))


def poner_cargas(lr, lp):
    md.ZY = np.vstack([np.hstack([cargas_ns(md.TU, lr), np.zeros((len(md.TU), 3))]),
                       np.hstack([cargas_ns(md.TN, lr), cargas_ns(md.TN, lp)])])


# ---------------------------------------------------------------- estimación anual del ancla3
def lambdas_y_inicio(fin):
    """λ por grilla y valores iniciales en dos pasos, con datos hasta fin (incluido)."""
    tau = np.array(PLAZOS_UF, float)
    zU = ZU_.iloc[:fin + 1].values
    BE = (ZN_[PLAZOS_UF] - ZU_).iloc[:fin + 1].values

    def sse(Yv, lam):
        X = cargas_ns(tau, lam)
        B = np.linalg.lstsq(X, Yv.T, rcond=None)[0]
        return ((Yv.T - X @ B) ** 2).sum()
    lr = GRILLA[np.argmin([sse(zU, l) for l in GRILLA])]
    lp = GRILLA[np.argmin([sse(BE, l) for l in GRILLA])]
    XR, XP = cargas_ns(tau, lr), cargas_ns(tau, lp)
    F0 = np.hstack([np.linalg.lstsq(XR, zU.T, rcond=None)[0].T, np.linalg.lstsq(XP, BE.T, rcond=None)[0].T])
    cpi = MM_["IPC12_HIST"].values[:fin + 1]; tpm = MM_["TPM"].values[:fin + 1]
    A = np.column_stack([np.ones(len(F0)), F0])
    ga = np.linalg.lstsq(A, cpi, rcond=None)[0]
    gi = np.linalg.lstsq(A, tpm, rcond=None)[0]
    mu = F0.mean(0); Xc = F0 - mu
    Phi = np.linalg.lstsq(Xc[:-1], Xc[1:], rcond=None)[0].T
    C = np.linalg.cholesky(np.cov((Xc[1:] - Xc[:-1] @ Phi.T).T))
    C[np.diag_indices(md.K)] = np.log(np.diag(C))
    h = np.r_[np.full(14, np.log(0.05 ** 2)), np.log(np.var(cpi - A @ ga)), np.log(np.var(tpm - A @ gi))]
    p = np.r_[mu, Phi.ravel(), C[md.TRIL], h, ga, gi]
    return lr, lp, np.delete(p, md.IGA0)


def ajustar_ancla3(fin):
    lr, lp, p0 = lambdas_y_inicio(fin)
    poner_cargas(lr, lp)
    Yt = Y[:fin + 1]

    def f(p):
        try:
            mu, Phi, Om, H, Z, c = md.desempacar(p)
            return -md.kalman(mu, Phi, Om, Om, H, Z, c, Yt)
        except np.linalg.LinAlgError:
            return 1e10
    r = minimize(f, p0, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 400000})
    return np.r_[lr, lp, r.x], -r.fun, bool(r.success)


def tarea_anual(anio):
    archivo = DATOS / f"pron_ancla3_rt_{anio}.npy"
    if archivo.exists():
        return anio, None, None
    fin = int(np.where(IDX == pd.Timestamp(f"{anio - 1}-12-31"))[0][0])
    x, ll, ok = ajustar_ancla3(fin)
    np.save(archivo, x)
    return anio, ll, ok


# ---------------------------------------------------------------- tarea mensual
def tarea_mensual(T):
    """Origen T (índice); pronostica Y[T+1]."""
    f = IDX[T + 1]
    x = np.load(DATOS / f"pron_ancla3_rt_{f.year}.npy")
    poner_cargas(x[0], x[1])
    mu, Phi, Om_a, H, Z, c = md.desempacar(x[2:])
    Yt = Y[:T + 1]

    def negll(th, modo, S=None):
        try:
            O = md.chol_a_cov(th[:md.NCOV0]); rest = th[md.NCOV0:]
            if modo == "const":
                return -md.kalman_var(mu, Phi, O, H, Z, c, Yt)
            if modo in ("escala", "bloque"):
                return -md.kalman_var(mu, Phi, O, H, Z, c, Yt, "regimen", S=S, Om1=md.omega1(O, modo, rest))
            if modo == "garch_reg":
                dv = np.repeat(np.exp(rest[2] * S / 2)[:, None], md.K, axis=1)
                return -md.kalman_var(mu, Phi, O, H, Z, c, Yt, "garch_reg", theta=rest[:2], dvec=dv)
            return -md.kalman_var(mu, Phi, O, H, Z, c, Yt, modo, theta=rest)
        except np.linalg.LinAlgError:
            return 1e10

    def fit(modo, th0, S=None):
        return minimize(negll, th0, args=(modo, S), method="L-BFGS-B", options={"maxiter": 2000}).x

    c0 = md.cov_a_chol(Om_a)
    pred = {}
    th_c = fit("const", c0); Oc = md.chol_a_cov(th_c)
    pred["const"] = md.kalman_var(mu, Phi, Oc, H, Z, c, Yt, pronostico=0)
    pred["ewma"] = md.kalman_var(mu, Phi, Oc, H, Z, c, Yt, "ewma", pronostico=0)
    for modo in ("garch_s", "garch_b"):
        th = fit(modo, np.r_[th_c, th_garch_ini(modo)])
        pred[modo] = md.kalman_var(mu, Phi, md.chol_a_cov(th[:md.NCOV0]), H, Z, c, Yt, modo,
                                   theta=th[md.NCOV0:], pronostico=0)
        if modo == "garch_s":
            th_gs = th
    # régimen: búsqueda en tiempo real (estimador rápido) y ajuste de Kalman en el split
    _, (_, xsm) = md.kalman(mu, Phi, Oc, Oc, H, Z, c, Yt, suavizar=True)
    E = md.innovaciones(xsm, mu, Phi)
    Zc = ZC.iloc[1:T + 1].reset_index(drop=True)
    r = md.buscar_umbral(E, Zc, spec="bloque")
    info = {"fecha": f, "split": r["split"], "candidato": r["candidato"], "umbral": r["umbral"]}
    if r["split"]:
        S = np.r_[0, (Zc[r["candidato"]].values > r["umbral"]).astype(int)]
        s_next = int(ZC[r["candidato"]].iloc[T + 1] > r["umbral"])
        info["regimen_pronostico"] = s_next
        for modo in ("escala", "bloque"):
            extra = [np.log(4.0)] if modo == "escala" else [np.log(2.0)] * 2
            th = fit(modo, np.r_[th_c, extra], S)
            O0 = md.chol_a_cov(th[:md.NCOV0])
            pred[f"regimen_{modo}"] = md.kalman_var(mu, Phi, O0, H, Z, c, Yt, "regimen", S=S,
                                                    Om1=md.omega1(O0, modo, th[md.NCOV0:]), pronostico=s_next)
        th = fit("garch_reg", np.r_[th_gs, np.log(2.0)], S.astype(float))
        dv = np.repeat(np.exp(th[-1] * S / 2)[:, None], md.K, axis=1)
        pred["garch_regimen"] = md.kalman_var(mu, Phi, md.chol_a_cov(th[:md.NCOV0]), H, Z, c, Yt, "garch_reg",
                                              theta=th[md.NCOV0:md.NCOV0 + 2], dvec=dv,
                                              pronostico=np.full(md.K, np.exp(th[-1] * s_next / 2)))
        info["garch_regimen_mult"] = float(np.exp(th[-1]))
    else:
        info["regimen_pronostico"] = None
        pred["regimen_escala"] = pred["regimen_bloque"] = pred["const"]
        pred["garch_regimen"] = pred["garch_s"]

    y = Y[T + 1]
    filas = []
    for m, (_, ym, V) in pred.items():
        fila = {"fecha": f, "modelo": m,
                "logscore_16": multivariate_normal.logpdf(y, ym, V),
                "logscore_10a": multivariate_normal.logpdf(y[[I_UF10, I_N10]], ym[[I_UF10, I_N10]],
                                                           V[np.ix_([I_UF10, I_N10], [I_UF10, I_N10])])}
        for nom, i in (("n10", I_N10), ("uf10", I_UF10)):
            e, sd = y[i] - ym[i], np.sqrt(V[i, i])
            fila.update({f"error_{nom}": e, f"sd_{nom}": sd, f"cubre90_{nom}": abs(e) <= Z90 * sd,
                         f"qlike_{nom}": e ** 2 / sd ** 2 - np.log(e ** 2 / sd ** 2 + 1e-12) - 1})
        filas.append(fila)
    return filas, info


def nw_t(d, lags=3):
    """Estadístico t de la media con error estándar de Newey–West."""
    d = np.asarray(d, float); n = len(d); u = d - d.mean()
    s = u @ u / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n
    return d.mean() / np.sqrt(s / n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", default="2016-01")
    args = ap.parse_args()
    primer = int(np.where(IDX == pd.Timestamp(args.desde) + pd.offsets.MonthEnd(0))[0][0])
    origenes = list(range(primer - 1, len(IDX) - 1))
    anios = sorted({IDX[T + 1].year for T in origenes})

    t0 = time.time()
    with Pool(os.cpu_count()) as pool:
        anual = pool.map(tarea_anual, anios, chunksize=1)
    print(f"Ancla3 anual ({len(anios)} años): {(time.time() - t0) / 60:.0f} min")
    filas_l = []
    for anio, ll, ok in anual:
        x = np.load(DATOS / f"pron_ancla3_rt_{anio}.npy")
        filas_l.append({"anio": anio, "lam_R": x[0], "lam_pi": x[1], "loglik": ll, "convergio": ok})
    pd.DataFrame(filas_l).to_csv(DATOS / "pronosticos_lambdas.csv", index=False)
    print(pd.DataFrame(filas_l).to_string(index=False))
    t0 = time.time()
    anclas = [np.load(DATOS / f"pron_ancla3_rt_{a}.npy") for a in anios]
    h = huella(Y, ZC.values, *anclas)
    out = mapa(tarea_mensual, origenes, origenes, DATOS / "parciales" / f"12_meses_{h}.pkl")
    print(f"Pronósticos ({len(origenes)} meses): {(time.time() - t0) / 60:.0f} min")

    dens = pd.DataFrame([f for filas, _ in out for f in filas])
    dens.to_csv(DATOS / "pronosticos_densidad.csv", index=False)
    pd.DataFrame([i for _, i in out]).to_csv(DATOS / "pronosticos_umbral.csv", index=False)

    res = []
    periodos = {"2016-2026": (None, None), "2016-2020": (None, "2020-12-31"), "2021-2026": ("2021-01-01", None)}
    for per, (a, b) in periodos.items():
        d = dens.copy()
        if a: d = d[d.fecha >= a]
        if b: d = d[d.fecha <= b]
        base = d[d.modelo == "const"].set_index("fecha")
        for m in MODELOS:
            g = d[d.modelo == m].set_index("fecha")
            fila = {"periodo": per, "modelo": m, "meses": len(g)}
            for k in ("logscore_16", "logscore_10a"):
                fila[k] = g[k].mean()
                if m != "const":
                    dif = g[k] - base[k]
                    t = nw_t(dif.values)
                    fila[f"{k}_dif_vs_const"] = dif.mean()
                    fila[f"{k}_p"] = 2 * norm.sf(abs(t))
            for nom in ("n10", "uf10"):
                fila[f"qlike_{nom}"] = g[f"qlike_{nom}"].mean()
                fila[f"cobertura90_{nom}"] = g[f"cubre90_{nom}"].mean()
                fila[f"rmse_{nom}"] = np.sqrt((g[f"error_{nom}"] ** 2).mean())
            res.append(fila)
    res = pd.DataFrame(res)
    res.to_csv(DATOS / "pronosticos_resumen.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
