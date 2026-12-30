"""Paso 20: p-valores por bootstrap del test 'régimen más allá del GARCH' (paso 15).

DGP: GARCH escalar del paso 11, sin régimen (la inflación no agrega nada). Se
simulan las 16 series y, con el régimen observado S_t = 1{IPC_{t−1} > 4,7} (fijo),
se reestiman garch_s, garch_escala y garch_bloque con el mismo estimador que 15.
  p_escala : P(LR escala vs garch_s ≥ observado)  ¿agrega el régimen al GARCH?
  p_bloque : P(LR bloque vs escala ≥ observado)   ¿cambia la composición?

Uso: python 20_bootstrap_garch_regimen.py [--reps 199] [--semilla 8081]
Salidas: datos/bootstrap_garch_regimen_replicas.csv, datos/bootstrap_garch_regimen.json
"""
import argparse
import importlib.util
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
from comun import DATOS

spec = importlib.util.spec_from_file_location("g15", "15_garch_regimen.py")
g15 = importlib.util.module_from_spec(spec); spec.loader.exec_module(g15)
mu, Phi, H, Zm, c = g15.mu, g15.Phi, g15.H, g15.Zm, g15.c
TH_GS = g15.TH_GS


def simular_garch(rng):
    O = md.chol_a_cov(TH_GS[:md.NCOV0]); L = np.linalg.cholesky(O); Oi = np.linalg.inv(O)
    (a, b), = md.garch_ab(TH_GS[md.NCOV0:], "garch_s")
    T_ = md.T_OBS; h = 1.0
    P = np.linalg.solve(np.eye(md.K ** 2) - np.kron(Phi, Phi), O.ravel()).reshape(md.K, md.K)
    X = np.empty((T_, md.K)); X[0] = mu + np.linalg.cholesky(P) @ rng.standard_normal(md.K)
    for t in range(1, T_):
        eta = np.sqrt(h) * (L @ rng.standard_normal(md.K))
        h = (1 - a - b) + a * (eta @ Oi @ eta) / md.K + b * h
        X[t] = mu + Phi @ (X[t - 1] - mu) + eta
    return c + X @ Zm.T + rng.standard_normal((T_, len(c))) * np.sqrt(H)


def fit(modo, Y, th0):
    r = minimize(g15.negll, th0, args=(modo, Y), method="L-BFGS-B", options={"maxiter": 4000})
    return -r.fun, r.x


def replica(semilla):
    rng = np.random.default_rng(semilla)
    Y = simular_garch(rng)
    ll_s, th_s = fit("garch_s", Y, TH_GS)
    ll_e, th_e = fit("garch_escala", Y, np.r_[th_s, np.log(1.5)])
    ll_b, _ = fit("garch_bloque", Y, np.r_[th_e, th_e[-1]])
    return {"semilla": semilla, "lr_escala": 2 * (ll_e - ll_s), "lr_bloque": 2 * (ll_b - ll_e)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=199)
    ap.add_argument("--semilla", type=int, default=8081)
    args = ap.parse_args()
    obs = pd.read_csv(DATOS / "garch_regimen_resultados.csv").set_index("modelo").loglik
    lr_e_obs = 2 * (obs["garch_escala"] - obs["garch_s"])
    lr_b_obs = 2 * (obs["garch_bloque"] - obs["garch_escala"])
    t0 = time.time()
    with Pool(os.cpu_count()) as pool:
        sim = pd.DataFrame(pool.map(replica, [args.semilla + r for r in range(args.reps)], chunksize=1))
    sim.to_csv(DATOS / "bootstrap_garch_regimen_replicas.csv", index=False)
    res = {"replicas": args.reps, "lr_escala_obs": lr_e_obs, "lr_bloque_obs": lr_b_obs,
           "p_escala": (1 + (sim.lr_escala >= lr_e_obs).sum()) / (1 + len(sim)),
           "p_bloque": (1 + (sim.lr_bloque >= lr_b_obs).sum()) / (1 + len(sim)),
           "crit95_escala": float(np.quantile(sim.lr_escala, 0.95)),
           "crit95_bloque": float(np.quantile(sim.lr_bloque, 0.95)),
           "minutos": round((time.time() - t0) / 60)}
    (DATOS / "bootstrap_garch_regimen.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
