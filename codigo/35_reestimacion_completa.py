"""Paso 35: ¿cuánto cambia el paso 33 si en cada réplica también se reestiman medición y dinámica?

Mismas réplicas (mismas semillas) que 33 --caso base. En cada una se reestiman los 92 parámetros del
modelo base con los datos simulados, partiendo del valor verdadero, y se repite toda la búsqueda.
Uso: python 35_reestimacion_completa.py [--reps 199]   Reanudable (datos/parciales/35.csv).
"""
import argparse
import importlib.util
import os
import time
from multiprocessing import Pool

import hibrido as hb
import numpy as np
import pandas as pd

import modelo as md
import rapido
from comun import CODIGO, DATOS

s = importlib.util.spec_from_file_location("g33", CODIGO / "33_busqueda_garch.py"); g = importlib.util.module_from_spec(s); s.loader.exec_module(g)
TH0 = np.load(DATOS / "busqueda_garch_base_theta0.npy"); P0 = md.parametros_ancla3(); B0 = g.B
LIM = 1e4                                          # fuera de este rango el filtro dejó de estar bien definido


def reestimar(Y):
    """rapido.ajustar_ancla3; si el optimizador termina en un punto donde el filtro no está definido,
    vuelve a partir desde el mejor punto visitado."""
    x, ll, ok, nit = rapido.ajustar_ancla3(Y, P0, maxiter=1500)
    if abs(ll) < LIM:
        return x, ll, ok, nit
    mejor = [-np.inf, P0.copy()]; orig = rapido.loglik

    def vigila(Ps, Y_):
        l = orig(Ps, Y_)
        if np.all(np.abs(l) < LIM) and l[0] > mejor[0]:
            mejor[:] = [l[0], Ps[0].copy()]
        return l
    rapido.loglik = vigila
    try:
        for k in range(8):
            antes = mejor[0]; x, ll, ok, nit = rapido.ajustar_ancla3(Y, mejor[1], maxiter=1500)
            if abs(ll) < LIM and mejor[0] - antes < 1e-2:
                break
    finally:
        rapido.loglik = orig
    return mejor[1], mejor[0], ok, nit


def replica(r):
    t0 = time.time(); c = g.config("base"); rng = np.random.default_rng([33000, r])
    Y = hb.simular(rng, g.B, TH0, np.zeros((md.T_OBS, 0))); Z = g.historias(rng, Y, c, "base")
    x, ll, ok, nit = reestimar(Y)
    try:
        g.B = hb.Base(*md.desempacar(x))
        try:
            ini = np.r_[md.cov_a_chol(g.B.Om), TH0[21:23]]
        except np.linalg.LinAlgError:                # covarianza casi singular: parte del valor verdadero
            ini = TH0
        a0, fil, _, _ = g.estimar(Y, Z, c, ini)
    finally:
        g.B = B0
    m = max(fil, key=lambda f: f[3])
    return {"replica": r, "lr_sup": 2 * (m[3] - a0[0]), "elegida": m[0], "corte": m[1], "ll": ll, "iter": nit, "convergio": ok, "segundos": time.time() - t0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=199); ap.add_argument("--desde", type=int, default=0); ap.add_argument("--nucleos", type=int, default=os.cpu_count()); A = ap.parse_args()
    par = DATOS / "parciales" / "35.csv"; ya = set(pd.read_csv(par).replica) if par.exists() else set()
    with Pool(A.nucleos) as pool:
        for d in pool.imap_unordered(replica, [r for r in range(A.desde, A.reps) if r not in ya]):
            pd.DataFrame([d]).to_csv(par, mode="a", header=not par.exists(), index=False)
