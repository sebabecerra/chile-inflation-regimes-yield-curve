"""Paso 7: inferencia con la búsqueda de umbral incluida, potencia y robustez.

Cada réplica simula curvas (16 series) del modelo ajustado, suaviza los factores
con el modelo base y repite la búsqueda completa de candidato y umbral
(modelo.buscar_umbral). Los candidatos IPC y TPM son los simulados (rezagados un
mes), de modo que el régimen que genera los datos, S_t = 1{IPC_{t−1} > umbral}, y
el IPC con que se busca son la misma serie; los demás candidatos (IMACEC, cobre,
VIX, Fed funds) se remuestrean en bloques de 12 meses.

Procesos generadores (DGP):
  nulo_sin_split : covarianza constante                         -> p-valor del split
  nulo_escala    : escala común en el split elegido (conjunta)  -> p-valor de composición
  alternativa    : escala por bloque en el split elegido (conj.) -> intervalos de Δs
  potencia_XX    : escala + reasignación de Δs = XX pp a 10 años -> potencia (XX = ±5, ±10, ±20;
                   positivo hacia inflación, negativo hacia la tasa real)
  nulo_garch     : GARCH escalar del paso 11, sin régimen          -> tamaño bajo volatilidad persistente

Requiere: 06_regimenes.py --conjunta (parámetros de escala y bloque).
Uso: python 07_simulacion.py [--reps 999] [--reps_potencia 499] [--semilla 2027]
Salidas: datos/simulacion_replicas.csv, datos/potencia.csv, datos/seleccion_simulada.csv,
         datos/inferencia_regimenes.json, datos/robustez_umbral.csv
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
from scipy.optimize import brentq

import modelo as md
from comun import DATOS, candidatos

PLAZOS = [2, 5, 10]
EPS = 0.05                       # tolerancia de equivalencia (5 pp)
BLOQUE = 12                      # largo de bloque del remuestreo (meses)

# ---------------------------------------------------------------- insumos
p_base = md.parametros_ancla3()
NB = len(p_base)
mu, Phi, Om_base, H, Zm, c = md.desempacar(p_base)
Zc = candidatos().reindex(md.IDX).iloc[1:]
sel = json.loads((DATOS / "regimenes_seleccion.json").read_text())
CAND, UMB = sel["candidato_usado"], sel["umbral"]


def omegas_conjunta(spec):
    x = np.load(DATOS / f"kalman_regimen_{spec}_params.npy")
    O0 = md.desempacar(x[:NB])[2]
    return O0, md.omega1(O0, spec, x[NB:])


def remuestrear(rng):
    n = len(Zc)
    inicios = rng.integers(0, n - BLOQUE + 1, size=int(np.ceil(n / BLOQUE)))
    filas = np.concatenate([np.arange(s, s + BLOQUE) for s in inicios])[:n]
    return Zc.iloc[filas].reset_index(drop=True)


I_IPC, I_TPM = 14, 15                         # columnas del IPC y la TPM en las 16 series
TH_GS = np.load(DATOS / "garch_params_garch_s.npy")


def simular_endogeno(rng, O0, O1, regla, garch=None):
    """Simula factores y series con el régimen determinado por el IPC simulado del mes
    anterior (S_t = 1{IPC_{t−1} > umbral}), o con un GARCH escalar sin régimen."""
    T_ = md.T_OBS
    L0, L1 = np.linalg.cholesky(O0), np.linalg.cholesky(O1)
    P = np.linalg.solve(np.eye(md.K ** 2) - np.kron(Phi, Phi), O0.ravel()).reshape(md.K, md.K)
    X = np.empty((T_, md.K)); Y = np.empty((T_, len(c))); S = np.zeros(T_, int)
    X[0] = mu + np.linalg.cholesky(P) @ rng.standard_normal(md.K)
    Y[0] = c + Zm @ X[0] + rng.standard_normal(len(c)) * np.sqrt(H)
    if garch is not None:
        Og = md.chol_a_cov(garch[:md.NCOV0]); Lg = np.linalg.cholesky(Og); Ogi = np.linalg.inv(Og)
        (a, b), = md.garch_ab(garch[md.NCOV0:], "garch_s"); h = 1.0
    for t in range(1, T_):
        if garch is not None:
            eta = np.sqrt(h) * (Lg @ rng.standard_normal(md.K))
            h = (1 - a - b) + a * (eta @ Ogi @ eta) / md.K + b * h
        else:
            if regla is not None and regla[0] == "ipc12":
                S[t] = int(Y[t - 1, I_IPC] > regla[1])
            eta = (L1 if S[t] else L0) @ rng.standard_normal(md.K)
        X[t] = mu + Phi @ (X[t - 1] - mu) + eta
        Y[t] = c + Zm @ X[t] + rng.standard_normal(len(c)) * np.sqrt(H)
    return Y, S


def candidatos_simulados(rng, Y):
    Zb = remuestrear(rng)
    Zb["ipc12"] = Y[:-1, I_IPC]
    Zb["tpm"] = Y[:-1, I_TPM]
    return Zb


def estadisticos(E, Zb):
    """Búsqueda + estadísticos en el split elegido (o el mejor, si gana 'sin split')."""
    r = md.buscar_umbral(E, Zb, spec="bloque")
    tab = r["tabla"]
    mejor = tab.loc[tab.bic.idxmin()]
    S = (Zb[mejor.candidato].values > mejor.umbral).astype(int)
    ll_e = md.ajustar_innov(E, S, "escala")[0]
    ll_b, O0, O1 = md.ajustar_innov(E, S, "bloque")
    out = {"split": r["split"], "candidato": mejor.candidato, "umbral": mejor.umbral,
           "lr_sup": r["lr_sup"], "lr_comp": 2 * (ll_b - ll_e)}
    for tau in PLAZOS:
        out[f"ds{tau}"] = md.composicion(O1, tau)[2] - md.composicion(O0, tau)[2]
    return out


def replica(arg):
    dgp, semilla, O0, O1, regla = arg
    rng = np.random.default_rng(semilla)
    Y, S = simular_endogeno(rng, O0, O1, regla, garch=TH_GS if dgp == "nulo_garch" else None)
    Zb = candidatos_simulados(rng, Y)
    _, (_, xsm) = md.kalman(mu, Phi, Om_base, Om_base, H, Zm, c, Y, suavizar=True)
    out = estadisticos(md.innovaciones(xsm, mu, Phi), Zb)
    out.update(dgp=dgp, semilla=semilla, meses_r1_dgp=int(S.sum()))
    return out


def ds_verdadero(O0, O1):
    return {tau: md.composicion(O1, tau)[2] - md.composicion(O0, tau)[2] for tau in PLAZOS}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=999)
    ap.add_argument("--reps_potencia", type=int, default=499)
    ap.add_argument("--semilla", type=int, default=2027)
    args = ap.parse_args()

    # estadísticos observados (datos reales)
    _, (_, xsm) = md.kalman(mu, Phi, Om_base, Om_base, H, Zm, c, md.Y_OBS, suavizar=True)
    E_obs = md.innovaciones(xsm, mu, Phi)
    obs = estadisticos(E_obs, Zc.reset_index(drop=True))
    print("Observado:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in obs.items()})

    # DGPs
    O0_e, O1_e = omegas_conjunta("escala")
    O0_b, O1_b = omegas_conjunta("bloque")
    regla = (CAND, UMB)
    dgps = {"nulo_sin_split": (Om_base, Om_base, None, args.reps),
            "nulo_escala": (O0_e, O1_e, regla, args.reps),
            "alternativa": (O0_b, O1_b, regla, args.reps),
            "nulo_garch": (Om_base, Om_base, None, args.reps)}
    s0 = md.composicion(O1_e, 10)[2]                     # participación inflación (igual en R0 y R1)
    for pp in (5, 10, 20, -5, -10, -20):                 # + hacia inflación, − hacia la tasa real
        f = lambda lg: md.composicion(md.omega1(O1_e, "bloque", [0.0, lg]), 10)[2] - (s0 + pp / 100)
        lg = brentq(f, 0, 3) if pp > 0 else brentq(f, -3, 0)
        dgps[f"potencia_{pp:+d}"] = (O0_e, md.omega1(O1_e, "bloque", [0.0, lg]), regla, args.reps_potencia)

    tareas, k = [], 0
    for nombre, (O0, O1, rg, R) in dgps.items():
        for r in range(R):
            tareas.append((nombre, args.semilla + k, O0, O1, rg)); k += 1
    t0 = time.time()
    with Pool(os.cpu_count()) as pool:
        filas = pool.map(replica, tareas, chunksize=4)
    sim = pd.DataFrame(filas)
    sim.to_csv(DATOS / "simulacion_replicas.csv", index=False)
    print(f"{len(sim)} réplicas en {time.time() - t0:.0f} s con {os.cpu_count()} procesos")

    # 1. ¿hay régimen? (nulo sin split)
    n0 = sim[sim.dgp == "nulo_sin_split"]
    p_split = (1 + (n0.lr_sup >= obs["lr_sup"]).sum()) / (1 + len(n0))
    ng = sim[sim.dgp == "nulo_garch"]
    p_split_garch = (1 + (ng.lr_sup >= obs["lr_sup"]).sum()) / (1 + len(ng))
    # 2. ¿cambia la composición? (nulo escala, búsqueda incluida)
    ne = sim[sim.dgp == "nulo_escala"]
    crit_comp = np.quantile(ne.lr_comp, 0.95)
    p_comp = (1 + (ne.lr_comp >= obs["lr_comp"]).sum()) / (1 + len(ne))
    p_ds10 = (1 + (ne.ds10.abs() >= abs(obs["ds10"])).sum()) / (1 + len(ne))
    # 3. intervalos simultáneos para Δs (alternativa ajustada, corregidos por sesgo)
    al = sim[sim.dgp == "alternativa"]
    verd = ds_verdadero(O0_b, O1_b)
    dev = np.column_stack([al[f"ds{t}"] - verd[t] for t in PLAZOS])
    sesgo, sd = dev.mean(0), dev.std(0, ddof=1)
    q = np.quantile(np.abs((dev - sesgo) / sd).max(1), 0.95)
    ic = {t: (obs[f"ds{t}"] - sesgo[i] - q * sd[i], obs[f"ds{t}"] - sesgo[i] + q * sd[i])
          for i, t in enumerate(PLAZOS)}
    equivalente = bool(-EPS < ic[10][0] and ic[10][1] < EPS)
    excluye_cero = bool(ic[10][0] > 0 or ic[10][1] < 0)
    veredicto = ("reasignación" if excluye_cero and not equivalente else
                 "composición estable" if equivalente else "inconcluso")

    inf = {"observado": {k: v for k, v in obs.items()},
           "p_split_ajustado": p_split, "p_split_bajo_garch": p_split_garch,
           "p_composicion_lr": p_comp, "p_ds10": p_ds10,
           "crit95_lr_comp": crit_comp, "q_simultaneo": q,
           "ic_simultaneo_ds": {str(t): ic[t] for t in PLAZOS},
           "ds_verdadero_dgp_alternativa": {str(t): verd[t] for t in PLAZOS},
           "tolerancia_eps": EPS, "veredicto_10a": veredicto}
    (DATOS / "inferencia_regimenes.json").write_text(json.dumps(inf, indent=1, default=float))

    # selección y potencia
    pasos = {cn: np.sort(md.grilla_umbrales(Zc[cn].values)) for cn in Zc}
    def cerca(row):
        g = pasos[CAND]
        return row.candidato == CAND and abs(np.searchsorted(g, row.umbral) - np.searchsorted(g, UMB)) <= 2
    resumen = []
    for nombre, g in sim.groupby("dgp", sort=False):
        resumen.append({"dgp": nombre, "replicas": len(g), "frac_split": g.split.mean(),
                        "frac_candidato_elegido": (g.candidato == CAND).mean(),
                        "frac_umbral_pm2": g.apply(cerca, axis=1).mean(),
                        "rechazo_composicion_5pct": ((g.lr_comp > crit_comp) & g.split).mean(),
                        "rechazo_split_5pct_sin_split": (g.lr_sup > np.quantile(n0.lr_sup, 0.95)).mean(),
                        "ds10_mediana": g.ds10.median()})
    pot = pd.DataFrame(resumen)
    pot.to_csv(DATOS / "potencia.csv", index=False)
    sim.groupby(["dgp", "candidato"]).size().unstack(fill_value=0).to_csv(DATOS / "seleccion_simulada.csv")

    # robustez del umbral: ±2 pasos de grilla en los datos reales
    g = pasos[CAND]
    i0 = int(np.argmin(np.abs(g - UMB)))
    rob = []
    for j in range(max(0, i0 - 2), min(len(g), i0 + 3)):
        S = (Zc[CAND].values > g[j]).astype(int)
        ll_e = md.ajustar_innov(E_obs, S, "escala")[0]
        ll_b, O0, O1 = md.ajustar_innov(E_obs, S, "bloque")
        rob.append({"umbral": g[j], "meses_r1": int(S.sum()), "lr_comp": 2 * (ll_b - ll_e),
                    **{f"ds{t}": md.composicion(O1, t)[2] - md.composicion(O0, t)[2] for t in PLAZOS}})
    pd.DataFrame(rob).to_csv(DATOS / "robustez_umbral.csv", index=False)

    print(json.dumps(inf, indent=1, default=float))
    print(pot.round(3).to_string(index=False))
    print(pd.DataFrame(rob).round(3).to_string(index=False))
