"""Paso 34: escala común contra escala por bloques dentro del GARCH, con la H0 correcta.

El paso 20 simulaba bajo un GARCH SIN régimen. Aquí H0 es el GARCH CON régimen de escala común:
    H0: Sigma_t = h_t exp(delta S_t) Omega     H1: Sigma_t = h_t D_t Omega D_t, D_t = diag(e^{dR S/2} I3, e^{dpi S/2} I3)
El corte queda fijo (S_t observado), como en el resto de las pruebas de composición. Además se simula
bajo H1 estimado para tener intervalos del cambio en la participación de la inflación a 10 años.

Uso: python 34_bloque_garch.py [--variable ipc12] [--corte 4.7] [--reps 999]
Reanudable (datos/parciales/34_*.csv). Salida: datos/bloque_garch_<variable>_<corte>.json
"""
import argparse
import json
import os
from multiprocessing import Pool

import hibrido as hb
import numpy as np
import pandas as pd

import modelo as md
from comun import DATOS, candidatos

B = hb.Base(*md.desempacar(md.parametros_ancla3())); T = md.T_OBS
TH0 = np.r_[md.cov_a_chol(B.Om), np.log(0.95 / 0.049), 0.0]
PL = (2, 5, 10)


def ds(t):
    O = md.chol_a_cov(t[:21]); d = np.repeat(np.exp(t[23:25] / 2), 3); O1 = d[:, None] * O * d
    return [100 * (md.composicion(O1, p)[2] - md.composicion(O, p)[2]) for p in PL]


def estimar(Y, S, th0):
    ys, cte = B.colapsar(Y)
    a = hb.nulo(B, ys, th0); e = hb.ajustar(B, ys, S, np.r_[a[1], .5], 0, hb.ampliar(a[2]), gtol=1e-3)
    b = hb.ajustar(B, ys, S, np.r_[e[1], e[1][-1]], 1, hb.ampliar(e[2]), gtol=1e-3)
    return a, e, b, cte


def replica(a):
    r, dgp, sem, th, S = a
    rng = np.random.default_rng([sem, dgp == "bloque", r])
    if dgp == "bloque":                              # dos indicadores: S en los factores reales, S en los de inflación
        Y = simular_bloque(rng, th, S)
    else:
        Y = hb.simular(rng, B, th, S)
    g, e, b, _ = estimar(Y, S, th[:23])
    return dict(zip(("replica", "dgp", "lr_escala", "lr_bloque", "ds2", "ds5", "ds10"),
                    (r, dgp, 2 * (e[0] - g[0]), 2 * (b[0] - e[0]), *ds(b[1]))))


def simular_bloque(rng, th, S):
    u = rng.standard_normal((T, 16)) * np.sqrt(B.H); em = np.ascontiguousarray(u @ B.W.T); ys = np.zeros((T, 6))
    hb.filtro(np.ascontiguousarray(th), B.mu, B.Phi, B.R, B.IKP, ys, S, 1, np.ones(T), 1, rng.standard_normal((T, 6)), rng.standard_normal(6), em, np.eye(6))
    return B.c + (ys - em) @ B.Z.T + u


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--variable", default="ipc12"); ap.add_argument("--corte", type=float, default=4.7)
    ap.add_argument("--reps", type=int, default=999); ap.add_argument("--semilla", type=int, default=34000); ap.add_argument("--nucleos", type=int, default=os.cpu_count())
    A = ap.parse_args(); nom = f"{A.variable}_{A.corte:g}"
    z = candidatos().reindex(md.IDX)[A.variable].values; S = np.r_[0.0, z[1:] > A.corte][:, None]
    g, e, b, cte = estimar(md.Y_OBS, S, TH0)
    print(f"{nom}: GARCH {g[0]+cte:.2f}, escala {e[0]+cte:.2f} (x{np.exp(e[1][-1]):.2f}), bloque {b[0]+cte:.2f} (x{np.exp(b[1][-2]):.2f}, x{np.exp(b[1][-1]):.2f}); ds {np.round(ds(b[1]), 2)}", flush=True)
    par = DATOS / "parciales" / f"34_{nom}.csv"; par.parent.mkdir(exist_ok=True)
    ya = set(map(tuple, pd.read_csv(par)[["dgp", "replica"]].values)) if par.exists() else set()
    tar = [(r, d, A.semilla, th, S) for d, th in (("escala", e[1]), ("bloque", b[1])) for r in range(A.reps) if (d, r) not in ya]
    with Pool(A.nucleos) as pool:
        for d in pool.imap_unordered(replica, tar):
            pd.DataFrame([d]).to_csv(par, mode="a", header=not par.exists(), index=False)
    s = pd.read_csv(par); n0, n1 = s[s.dgp == "escala"], s[s.dgp == "bloque"]; lr = 2 * (b[0] - e[0]); obs = np.array(ds(b[1]))
    D = n1[["ds2", "ds5", "ds10"]].values - obs; m, sd = D.mean(0), D.std(0, ddof=1); q = np.quantile(np.abs((D - m) / sd).max(1), .95)
    res = {"variable": A.variable, "corte": A.corte, "meses": int(S.sum()), "replicas": len(n0), "lr_escala": 2 * (e[0] - g[0]), "lr_bloque": lr,
           "p_bloque": float((1 + (n0.lr_bloque >= lr).sum()) / (1 + len(n0))), "critico95": float(n0.lr_bloque.quantile(.95)),
           "mult_comun": np.exp(e[1][-1]), "mult_R": np.exp(b[1][-2]), "mult_pi": np.exp(b[1][-1]),
           "ds_inflacion_pp": dict(zip(map(str, PL), obs)), "ic95_simultaneo": {str(p): [obs[i] - m[i] - q * sd[i], obs[i] - m[i] + q * sd[i]] for i, p in enumerate(PL)},
           "ic90_10a": [obs[2] - m[2] - np.quantile(D[:, 2] - m[2], .95), obs[2] - m[2] - np.quantile(D[:, 2] - m[2], .05)]}
    (DATOS / f"bloque_garch_{nom}.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float))
