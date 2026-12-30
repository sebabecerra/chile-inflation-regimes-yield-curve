"""Paso 18: sensibilidad del modelo base y del resultado de composición.

  1. Cargas Nelson–Siegel: λ_R y λ_π ±20%. Se reestima el modelo ancla3 completo con
     cada par (λ_R, λ_π) y se repite la búsqueda y la composición (estimador rápido).
  2. Valores iniciales: el modelo ancla3 se reestima desde 5 puntos perturbados.
  3. Media de los factores dependiente del régimen: las innovaciones se centran dentro
     de cada régimen antes de ajustar escala y escala por bloque.
  4. Identificación: hessiano numérico de la log-verosimilitud de ancla3 en el óptimo
     (autovalores, número de condición) y errores estándar.
  5. Registro de convergencia de cada optimización.

Uso: python 18_sensibilidad.py
Salidas: datos/sensibilidad.csv, datos/sensibilidad_identificacion.json
"""
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import modelo as md
from comun import DATOS, LAM_PI, LAM_R, candidatos, cargas_ns
from reanudar import huella, mapa

P_BASE = md.parametros_ancla3()
Zc = candidatos().reindex(md.IDX).iloc[1:]
sel = json.loads((DATOS / "regimenes_seleccion.json").read_text())
CAND, UMB = sel["candidato_usado"], sel["umbral"]


def poner_cargas(lr, lp):
    md.ZY = np.vstack([np.hstack([cargas_ns(md.TU, lr), np.zeros((len(md.TU), 3))]),
                       np.hstack([cargas_ns(md.TN, lr), cargas_ns(md.TN, lp)])])


def negll(p):
    try:
        mu, Phi, O, H, Z, c = md.desempacar(p)
        if np.max(np.abs(np.linalg.eigvals(Phi))) >= 1:
            return 1e10
        return -md.kalman(mu, Phi, O, O, H, Z, c, md.Y_OBS)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return 1e10


def composicion_rapida(p, demean=False, cand=None, umb=None):
    mu, Phi, O, H, Z, c = md.desempacar(p)
    _, (_, xsm) = md.kalman(mu, Phi, O, O, H, Z, c, md.Y_OBS, suavizar=True)
    E = md.innovaciones(xsm, mu, Phi)
    if cand is None:
        r = md.buscar_umbral(E, Zc.reset_index(drop=True), spec="bloque")
        m = r["tabla"].loc[r["tabla"].bic.idxmin()]
        cand, umb, split = m.candidato, m.umbral, r["split"]
    else:
        split = None
    S = (Zc[cand].values > umb).astype(int)
    if demean:
        E = E.copy()
        for s in (0, 1):
            E[S == s] -= E[S == s].mean(0)
    ll_e = md.ajustar_innov(E, S, "escala")[0]
    ll_b, O0, O1 = md.ajustar_innov(E, S, "bloque")
    out = {"split": split, "candidato": cand, "umbral": umb, "meses_r1": int(S.sum()), "lr_comp": 2 * (ll_b - ll_e)}
    for t in (2, 5, 10):
        a, b = md.composicion(O0, t), md.composicion(O1, t)
        out[f"razon_var_{t}a"], out[f"share_real_R0_{t}a"], out[f"ds_real_{t}a"] = b[0] / a[0], a[1], b[1] - a[1]
    return out


def inicio_factible(rng, sd=0.1, maximo=1_000_000):
    """Punto inicial perturbado, repitiendo el sorteo hasta que Φ sea estacionaria y la verosimilitud exista."""
    for n in range(1, maximo + 1):
        p0 = P_BASE + rng.normal(0, sd, len(P_BASE))
        if np.max(np.abs(np.linalg.eigvals(md.desempacar(p0)[1]))) < 1 and negll(p0) < 1e10:
            return p0, n
    raise RuntimeError("no se encontró un punto inicial factible")


def tarea(arg):
    nombre, lr, lp, p0 = arg
    poner_cargas(lr, lp)
    t0 = time.time()
    r = minimize(negll, p0, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 400000})
    out = {"caso": nombre, "lam_R": lr, "lam_pi": lp, "loglik": -r.fun, "convergio": bool(r.success),
           "iteraciones": r.nit, "minutos": round((time.time() - t0) / 60, 1),
           "max_autovalor_Phi": float(np.max(np.abs(np.linalg.eigvals(md.desempacar(r.x)[1]))))}
    out.update(composicion_rapida(r.x))
    np.save(DATOS / f"sensibilidad_params_{nombre}.npy", r.x)
    return out


def hessiano(f, x, h=1e-4):
    n = len(x)
    Hm = np.zeros((n, n))
    f0 = f(x)
    for i in range(n):
        ei = np.zeros(n); ei[i] = h
        fpi, fmi = f(x + ei), f(x - ei)
        Hm[i, i] = (fpi - 2 * f0 + fmi) / h ** 2
        for j in range(i):
            ej = np.zeros(n); ej[j] = h
            Hm[i, j] = Hm[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h ** 2)
    return Hm


if __name__ == "__main__":
    rng = np.random.default_rng(1818)
    tareas = [(f"lam_R_{k}", LAM_R * k, LAM_PI, P_BASE) for k in (0.8, 1.2)]
    tareas += [(f"lam_pi_{k}", LAM_R, LAM_PI * k, P_BASE) for k in (0.8, 1.2)]
    claves = [t[0] for t in tareas]
    for i in range(1, 6):
        p0, n = inicio_factible(rng)
        print(f"inicio_{i}: factible en el sorteo {n}, loglik inicial {-negll(p0):.1f}", flush=True)
        tareas.append((f"inicio_{i}", LAM_R, LAM_PI, p0))
        claves.append(f"inicio_{i}_{huella(p0)}")
    t0 = time.time()
    h = huella(md.Y_OBS, P_BASE, Zc.values, LAM_R, LAM_PI)
    filas = mapa(tarea, tareas, claves, DATOS / "parciales" / f"18_casos_{h}.pkl")
    poner_cargas(LAM_R, LAM_PI)
    base = {"caso": "base", "lam_R": LAM_R, "lam_pi": LAM_PI, "loglik": -negll(P_BASE), "convergio": True,
            "max_autovalor_Phi": float(np.max(np.abs(np.linalg.eigvals(md.desempacar(P_BASE)[1]))))}
    base.update(composicion_rapida(P_BASE))
    dm = {"caso": "media por régimen (umbral de 06)", "lam_R": LAM_R, "lam_pi": LAM_PI}
    dm.update(composicion_rapida(P_BASE, demean=True, cand=CAND, umb=UMB))
    tab = pd.DataFrame([base] + filas + [dm])
    tab.to_csv(DATOS / "sensibilidad.csv", index=False)
    print(f"Optimizaciones en {(time.time() - t0) / 60:.0f} min")
    pd.set_option("display.width", 250)
    print(tab[["caso", "loglik", "convergio", "iteraciones", "max_autovalor_Phi", "candidato", "umbral",
               "lr_comp", "razon_var_10a", "share_real_R0_10a", "ds_real_10a"]].round(3).to_string(index=False))

    # identificación en el óptimo base
    t0 = time.time()
    Hm = hessiano(negll, P_BASE)
    ev = np.linalg.eigvalsh((Hm + Hm.T) / 2)
    try:
        se = np.sqrt(np.diag(np.linalg.inv(Hm)))
    except np.linalg.LinAlgError:
        se = np.full(len(P_BASE), np.nan)
    ident = {"parametros": len(P_BASE), "autovalor_min": float(ev.min()), "autovalor_max": float(ev.max()),
             "autovalores_no_positivos": int((ev <= 0).sum()), "numero_condicion": float(ev.max() / max(ev.min(), 1e-300)),
             "se_max": float(np.nanmax(se)), "se_mediana": float(np.nanmedian(se)), "minutos": round((time.time() - t0) / 60, 1)}
    (DATOS / "sensibilidad_identificacion.json").write_text(json.dumps(ident, indent=1))
    print(json.dumps(ident, indent=1))
