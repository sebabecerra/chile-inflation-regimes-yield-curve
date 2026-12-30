"""Paso 21: p-valor bootstrap de la escala por factor contra la escala común.

Mismo estimador que 08 (covarianzas por verosimilitud de Kalman, medición y dinámica
fijas en ancla3, split fijo en el de 06). Se simula bajo la escala común ajustada y en
cada réplica se estiman la escala común y la escala por factor (5 parámetros más). La
escala por factor parte del óptimo de la escala común, que es un caso particular, así
que LR >= 0 salvo error numérico. El avance queda en datos/parciales.

Uso: python 21_bootstrap_factor.py [--reps 499] [--semilla 7071]
Salidas: datos/bootstrap_factor_replicas.csv, datos/bootstrap_factor.json
"""
import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import modelo as md
from comun import DATOS, candidatos
from reanudar import huella, mapa

p_base = md.parametros_ancla3()
mu, Phi, Om_base, H, Zm, c = md.desempacar(p_base)
sel = json.loads((DATOS / "regimenes_seleccion.json").read_text())
z = candidatos().reindex(md.IDX)[sel["candidato_usado"]].values
S = np.r_[0, (z[1:] > sel["umbral"]).astype(int)]


def ajustar(Y, spec, th0):
    def f(th):
        try:
            O0 = md.chol_a_cov(th[:md.NCOV0])
            return -md.kalman(mu, Phi, O0, md.omega1(O0, spec, th[md.NCOV0:]), H, Zm, c, Y, S=S)
        except np.linalg.LinAlgError:
            return 1e10
    r = minimize(f, th0, method="L-BFGS-B", options={"maxiter": 3000})
    return -r.fun, r.x, bool(r.success)


def desde_escala(th_e):
    """La escala común escrita como escala por factor: d_j = sqrt(kappa) para todo j."""
    return np.r_[th_e[:md.NCOV0], np.full(6, th_e[-1] / 2)]


def comparar(Y, th_e0):
    ll_e, th_e, ok_e = ajustar(Y, "escala", th_e0)
    ll_f, th_f, ok_f = ajustar(Y, "factor", desde_escala(th_e))
    return ll_e, th_e, ok_e, ll_f, th_f, ok_f


def replica(arg):
    semilla, th_dgp = arg
    O0 = md.chol_a_cov(th_dgp[:md.NCOV0])
    _, Y = md.simular(np.random.default_rng(semilla), mu, Phi, O0, md.omega1(O0, "escala", th_dgp[md.NCOV0:]), H, Zm, c, S)
    ll_e, _, ok_e, ll_f, _, ok_f = comparar(Y, th_dgp)
    return {"semilla": semilla, "lr": 2 * (ll_f - ll_e), "convergio_escala": ok_e, "convergio_factor": ok_f}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=499)
    ap.add_argument("--semilla", type=int, default=7071)
    args = ap.parse_args()
    t0 = time.time()
    ll_e, th_e, ok_e, ll_f, th_f, ok_f = comparar(md.Y_OBS, np.r_[md.cov_a_chol(Om_base), np.log(4.0)])
    # segundo punto de partida para la escala por factor: el óptimo guardado por 17
    ll_f2, th_f2, ok_f2 = ajustar(md.Y_OBS, "factor", np.load(DATOS / "bootstrap_specs_theta_factor.npy"))
    # la equivalencia escala = factor con d comunes debe dar la misma verosimilitud
    O0 = md.chol_a_cov(th_e[:md.NCOV0])
    assert np.allclose(md.omega1(O0, "escala", th_e[md.NCOV0:]), md.omega1(O0, "factor", desde_escala(th_e)[md.NCOV0:]))
    lr_obs = 2 * (max(ll_f, ll_f2) - ll_e)
    print(f"Observado ({time.time() - t0:.0f} s): escala {ll_e:.3f} ({ok_e}), factor {ll_f:.3f} ({ok_f}) / {ll_f2:.3f} ({ok_f2}), LR {lr_obs:.3f}", flush=True)
    semillas = [args.semilla + r for r in range(args.reps)]
    h = huella(md.Y_OBS, p_base, S, np.round(th_e, 6))
    t0 = time.time()
    sim = pd.DataFrame(mapa(replica, [(s, th_e) for s in semillas], semillas, DATOS / "parciales" / f"21_replicas_{h}.pkl"))
    sim.to_csv(DATOS / "bootstrap_factor_replicas.csv", index=False)
    print(f"{len(sim)} réplicas en {(time.time() - t0) / 60:.0f} min")

    def pval(x):
        return (1 + int((x.lr >= lr_obs).sum())) / (1 + len(x))
    conv = sim[sim.convergio_escala & sim.convergio_factor]
    res = {"replicas": len(sim), "ll_escala": ll_e, "ll_factor": max(ll_f, ll_f2), "lr_factor": lr_obs,
           "convergio_escala_obs": ok_e, "convergio_factor_obs": ok_f, "p_factor_lr": pval(sim),
           "p_solo_convergidas": pval(conv), "n_convergidas": len(conv), "excedencias": int((sim.lr >= lr_obs).sum()),
           "crit95_lr": sim.lr.quantile(0.95), "crit90_lr": sim.lr.quantile(0.90), "media_lr": sim.lr.mean(), "min_lr": sim.lr.min(),
           "frac_convergio_escala": sim.convergio_escala.mean(), "frac_convergio_factor": sim.convergio_factor.mean()}
    (DATOS / "bootstrap_factor.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
