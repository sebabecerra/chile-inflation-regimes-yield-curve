"""Paso 8: bootstrap paramétrico con la verosimilitud del filtro de Kalman, split fijo.

Complementa a 07 (que usa el estimador rápido sobre factores suavizados). Aquí
el estimador es el mismo para el dato observado y para cada réplica:
  máxima verosimilitud de Kalman de las covarianzas (Ω₀ y los parámetros del
  régimen), con medición y dinámica fijas en el modelo ancla3.
El split queda fijo en el elegido por 06 (la búsqueda ya se validó en 07).

  nulo_escala : DGP = escala común ajustada  -> p-valor del test bloque vs escala
  alternativa : DGP = escala por bloque ajustada -> intervalos simultáneos para Δs

Uso: python 08_bootstrap_conjunto.py [--reps 199] [--semilla 4041]
Salidas: datos/bootstrap_conjunto_replicas.csv, datos/bootstrap_conjunto.json
"""
import argparse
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

PLAZOS = [2, 5, 10]
EPS = 0.05
mu, Phi, Om_base, H, Zm, c = md.desempacar(md.parametros_ancla3())
sel = json.loads((DATOS / "regimenes_seleccion.json").read_text())
z = candidatos().reindex(md.IDX)[sel["candidato_usado"]].values
S = np.r_[0, (z[1:] > sel["umbral"]).astype(int)]


def covarianzas(theta, spec):
    O0 = md.chol_a_cov(theta[:md.NCOV0])
    return O0, md.omega1(O0, spec, theta[md.NCOV0:])


def ajustar(Y, spec, theta0):
    def f(th):
        try:
            O0, O1 = covarianzas(th, spec)
        except np.linalg.LinAlgError:
            return 1e10
        return -md.kalman(mu, Phi, O0, O1, H, Zm, c, Y, S=S)
    r = minimize(f, theta0, method="L-BFGS-B", options={"maxiter": 2000})
    return -r.fun, r.x


def ds(theta, spec):
    O0, O1 = covarianzas(theta, spec)
    return {t: md.composicion(O1, t)[2] - md.composicion(O0, t)[2] for t in PLAZOS}


def replica(arg):
    dgp, semilla, th_dgp, spec_dgp, th_e0, th_b0 = arg
    rng = np.random.default_rng(semilla)
    O0, O1 = covarianzas(th_dgp, spec_dgp)
    _, Y = md.simular(rng, mu, Phi, O0, O1, H, Zm, c, S)
    out = {"dgp": dgp, "semilla": semilla}
    ll_b, th_b = ajustar(Y, "bloque", th_b0)
    if dgp == "nulo_escala":
        ll_e, _ = ajustar(Y, "escala", th_e0)
        out["lr_comp"] = 2 * (ll_b - ll_e)
    out.update({f"ds{t}": v for t, v in ds(th_b, "bloque").items()})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=199)
    ap.add_argument("--semilla", type=int, default=4041)
    args = ap.parse_args()

    # estimación observada con el mismo estimador
    t0 = time.time()
    c0 = md.cov_a_chol(Om_base)
    ll_e, th_e = ajustar(md.Y_OBS, "escala", np.r_[c0, np.log(4.0)])
    ll_b, th_b = ajustar(md.Y_OBS, "bloque", np.r_[c0, np.log(2.0), np.log(2.0)])
    obs = {"ll_escala": ll_e, "ll_bloque": ll_b, "lr_comp": 2 * (ll_b - ll_e),
           **{f"ds{t}": v for t, v in ds(th_b, "bloque").items()}}
    print(f"Observado ({time.time() - t0:.0f} s):", {k: round(v, 4) for k, v in obs.items()})

    tareas = []
    for r in range(args.reps):
        tareas.append(("nulo_escala", args.semilla + r, th_e, "escala", th_e, np.r_[th_e[:md.NCOV0], th_e[-1] / 2, th_e[-1] / 2]))
        tareas.append(("alternativa", args.semilla + 10_000 + r, th_b, "bloque", th_e, th_b))
    t0 = time.time()
    with Pool(os.cpu_count()) as pool:
        filas = pool.map(replica, tareas, chunksize=1)
    sim = pd.DataFrame(filas)
    sim.to_csv(DATOS / "bootstrap_conjunto_replicas.csv", index=False)
    print(f"{len(sim)} réplicas en {(time.time() - t0) / 60:.0f} min")

    ne, al = sim[sim.dgp == "nulo_escala"], sim[sim.dgp == "alternativa"]
    p_comp = (1 + (ne.lr_comp >= obs["lr_comp"]).sum()) / (1 + len(ne))
    verd = ds(th_b, "bloque")
    dev = np.column_stack([al[f"ds{t}"] - verd[t] for t in PLAZOS])
    sesgo, sd = dev.mean(0), dev.std(0, ddof=1)
    q = np.quantile(np.abs((dev - sesgo) / sd).max(1), 0.95)
    ic = {t: (obs[f"ds{t}"] - sesgo[i] - q * sd[i], obs[f"ds{t}"] - sesgo[i] + q * sd[i]) for i, t in enumerate(PLAZOS)}
    d10 = dev[:, 2] - sesgo[2]
    ic90 = (obs["ds10"] - sesgo[2] - np.quantile(d10, 0.95), obs["ds10"] - sesgo[2] - np.quantile(d10, 0.05))
    equiv = bool(-EPS < ic[10][0] and ic[10][1] < EPS)
    cero = bool(ic[10][0] > 0 or ic[10][1] < 0)
    res = {"observado": obs, "p_composicion_lr": p_comp, "crit95_lr": float(np.quantile(ne.lr_comp, 0.95)),
           "sesgo": dict(zip(map(str, PLAZOS), sesgo)), "sd": dict(zip(map(str, PLAZOS), sd)), "q_simultaneo": q,
           "ic_simultaneo_95": {str(t): ic[t] for t in PLAZOS}, "ic_marginal_90_10a": ic90,
           "veredicto_10a": "reasignación" if cero and not equiv else "composición estable" if equiv else "inconcluso",
           "replicas": args.reps}
    (DATOS / "bootstrap_conjunto.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
