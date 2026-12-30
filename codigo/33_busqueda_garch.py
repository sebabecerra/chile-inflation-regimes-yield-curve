"""Paso 33: búsqueda del régimen dentro del GARCH y bootstrap que repite toda la búsqueda.

H0: Sigma_t = h_t Omega.   H1: Sigma_t = h_t exp(delta S_t) Omega, S_t = 1{z_{j,t-1} > c}.
En los datos y en cada réplica simulada bajo H0 se reestima el GARCH y se recorren las variables y
todos los cortes admisibles; en cada corte se estiman juntos las 21 covarianzas, los 2 parámetros
del GARCH y delta (verosimilitud de Kalman; medición y dinámica fijas en el modelo base).
La volatilidad simulada sigue la regla de innovaciones filtradas del modelo; IPC y TPM son los del
sistema simulado; las demás candidatas se remuestrean juntas en bloques de 12 meses.

Uso: python 33_busqueda_garch.py [--caso base] [--reps 999] [--semilla 33000] [--nucleos N]
Casos: base, fijas, min10, min15, min25, sin0809, sin2123, core, ipc_sobre_vix, vix_sobre_ipc
Fin de mes: correr el mismo script dentro de fin_de_mes/codigo.
Reanudable: cada réplica se guarda en datos/parciales/33_<caso>.csv.
Salidas: datos/busqueda_garch_<caso>.csv (todos los cortes en los datos) y .json (resumen).
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import hibrido as hb
import numpy as np
import pandas as pd

import modelo as md
from comun import DATOS, candidatos

B = hb.Base(*md.desempacar(md.parametros_ancla3()))
T = md.T_OBS
FECHAS = md.IDX[1:]
ZC = candidatos().reindex(md.IDX).iloc[1:].reset_index(drop=True)
EXTERNAS = ["imacec_aa", "cobre_aa", "vix", "fed_funds"]
CASOS = ["base", "fijas", "min10", "min15", "min25", "sin0809", "sin2123", "core", "ipc_sobre_vix", "vix_sobre_ipc"]
TH0 = np.r_[md.cov_a_chol(B.Om), np.log(0.95 / 0.049), 0.0]


def leer_core():
    d = pd.read_csv(DATOS / "ipc_sin_volatiles.csv", parse_dates=[0], index_col=0).iloc[:, 0]
    d.index = d.index + pd.offsets.MonthEnd(0)
    return (100 * (d / d.shift(12) - 1)).shift(1).reindex(md.IDX).iloc[1:].values


def config(caso):
    c = {"minimo": 0.20, "peso": None, "vars": list(ZC.columns), "previa": None}
    if caso.startswith("min"):
        c["minimo"] = int(caso[3:]) / 100
    if caso in ("sin0809", "sin2123"):
        a = md.IDX.year; c["peso"] = np.where((a >= 2008) & (a <= 2009) if caso == "sin0809" else (a >= 2021) & (a <= 2023), 0.0, 1.0)
    if caso == "core":
        c["vars"] = ["core"] + [v for v in ZC.columns if v != "ipc12"]
    if caso == "ipc_sobre_vix":
        c["vars"], c["previa"] = ["ipc12"], "vix"
    if caso == "vix_sobre_ipc":
        c["vars"], c["previa"] = ["vix"], "ipc12"
    return c


def estimar(Y, Z, c, th0):
    """LR máximo de agregar un régimen buscado. Con 'previa', primero se busca el corte de esa variable."""
    ys, cte = B.colapsar(Y)
    a0 = hb.nulo(B, ys, th0, peso=c["peso"]); S0 = None; pre = None
    if c["previa"]:
        f = max(hb.buscar(B, ys, Z, [c["previa"]], a0, minimo=c["minimo"], peso=c["peso"]), key=lambda x: x[3])
        S0 = np.r_[0.0, Z[c["previa"]] > f[1]][:, None]
        a0 = hb.ajustar(B, ys, S0, f[4], Hi=hb.ampliar(a0[2]), peso=c["peso"], gtol=1e-3); pre = f[1]
    fil = hb.buscar(B, ys, Z, c["vars"], a0, S0, c["minimo"], c["peso"])
    return a0, fil, pre, S0


def historias(rng, Y, c, caso):
    """Candidatas de una réplica."""
    n = T - 1
    if c["previa"]:                                  # H0 condicional a la otra variable: historias observadas
        return {k: ZC[k].values for k in ZC}
    st = rng.integers(0, n - 11, size=n // 12 + 1)
    f = np.arange(n) if caso == "fijas" else np.concatenate([np.arange(s, s + 12) for s in st])[:n]
    Z = {k: ZC[k].values[f] for k in EXTERNAS}
    Z["ipc12"], Z["tpm"] = Y[:-1, 14], Y[:-1, 15]
    if caso == "core":
        Z["core"] = CORE[f]
    return Z


def replica(a):
    r, semilla, caso, th, S = a
    t0 = time.time(); c = config(caso); rng = np.random.default_rng([semilla, r])
    Y = hb.simular(rng, B, th, np.zeros((T, 0)) if S is None else S)
    a0, fil, pre, _ = estimar(Y, historias(rng, Y, c, caso), c, th[:23])
    d = {"replica": r, "ll0": a0[0]}
    for nm in c["vars"]:
        g = [x for x in fil if x[0] == nm]
        m = max(g, key=lambda x: x[3]) if g else (nm, np.nan, np.nan, np.nan)
        d[f"lr_{nm}"], d[f"corte_{nm}"] = 2 * (m[3] - a0[0]), m[1]
    al, be = md.garch_ab(a0[1][21:23], "garch_s")[0]
    d.update(alfa=al, beta=be, segundos=time.time() - t0)
    return d


CORE = leer_core() if (DATOS / "ipc_sin_volatiles.csv").exists() else None

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--caso", choices=CASOS, default="base"); ap.add_argument("--reps", type=int, default=999)
    ap.add_argument("--semilla", type=int, default=33000); ap.add_argument("--nucleos", type=int, default=os.cpu_count())
    A = ap.parse_args(); c = config(A.caso); t0 = time.time()
    Zobs = {k: ZC[k].values for k in ZC}
    if A.caso == "core":
        Zobs["core"] = CORE
    a0, fil, pre, S0 = estimar(md.Y_OBS, Zobs, c, TH0)
    cte = B.colapsar(md.Y_OBS)[1]
    tab = pd.DataFrame([(v, u, fr, l + cte, 2 * (l - a0[0]), np.exp(t[-1]), *md.garch_ab(t[21:23], "garch_s")[0]) for v, u, fr, l, t in fil],
                       columns=["variable", "corte", "fraccion", "loglik", "lr", "multiplicador", "alfa", "beta"])
    tab.to_csv(DATOS / f"busqueda_garch_{A.caso}.csv", index=False)
    mej = tab.loc[tab.groupby("variable").lr.idxmax()].sort_values("lr", ascending=False)
    print(f"[{A.caso}] ll H0 {a0[0] + cte:.3f}  previa {pre}  ({time.time() - t0:.0f} s)"); print(mej.round(3).to_string(index=False), flush=True)
    if c["previa"] is None:
        np.save(DATOS / f"busqueda_garch_{A.caso}_theta0.npy", a0[1])
        np.save(DATOS / f"busqueda_garch_{A.caso}_theta1.npy", max(fil, key=lambda x: x[3])[4])
    if not A.reps:
        raise SystemExit
    par = DATOS / "parciales" / f"33_{A.caso}.csv"; par.parent.mkdir(exist_ok=True)
    hechas = set(pd.read_csv(par).replica) if par.exists() else set()
    tareas = [(r, A.semilla, A.caso, a0[1], S0) for r in range(A.reps) if r not in hechas]
    with Pool(A.nucleos) as pool:
        for i, d in enumerate(pool.imap_unordered(replica, tareas)):
            pd.DataFrame([d]).to_csv(par, mode="a", header=not par.exists(), index=False)
            if i % 50 == 49:
                print(f"  {i + 1 + len(hechas)} réplicas, {(time.time() - t0) / 60:.1f} min", flush=True)
    s = pd.read_csv(par).drop_duplicates("replica").sort_values("replica"); s = s[s.replica < A.reps]
    L = s[[f"lr_{v}" for v in c["vars"]]]; sup = L.max(axis=1); el = L.idxmax(axis=1).str[3:]
    m = mej.iloc[0]; p = lambda x, o: float((1 + (x >= o).sum()) / (1 + len(x)))
    res = {"caso": A.caso, "replicas": len(s), "elegida": m.variable, "corte": m.corte, "fraccion": m.fraccion, "lr_sup": m.lr, "multiplicador": m.multiplicador,
           "corte_previa": pre, "p": p(sup, m.lr), "critico95": float(sup.quantile(.95)), "critico99": float(sup.quantile(.99)),
           "frecuencia_seleccion_H0": el.value_counts(normalize=True).round(4).to_dict(),
           "por_variable": {r.variable: {"corte": r.corte, "lr": r.lr, "multiplicador": r.multiplicador, "p_busqueda_completa": p(sup, r.lr),
                                         "p_solo_esa_variable": p(s[f"lr_{r.variable}"], r.lr)} for r in mej.itertuples()},
           "minutos": round(s.segundos.sum() / 60 / A.nucleos, 1)}
    (DATOS / f"busqueda_garch_{A.caso}.json").write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
    print(json.dumps(res, indent=1, default=float, ensure_ascii=False))
