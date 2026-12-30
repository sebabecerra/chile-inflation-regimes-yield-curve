"""Paso 17: participaciones e intervalos para escala por factor y covarianza libre.

Igual que 08 (bootstrap paramétrico con la verosimilitud de Kalman, medición y
dinámica fijas en ancla3, split fijo en el de 06), pero el DGP y el estimador son
la especificación misma. Así la tabla de composición cubre las cinco covarianzas:
constante y escala (Δs = 0 por construcción), bloque (08), factor y libre (aquí).

Uso: python 17_bootstrap_specs.py [--reps 499] [--semilla 6061]
Salidas: datos/bootstrap_specs_replicas.csv, datos/bootstrap_specs.json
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

PLAZOS = [2, 5, 10]
EPS = 0.05
SPECS = ["factor", "libre"]
p_base = md.parametros_ancla3()
mu, Phi, Om_base, H, Zm, c = md.desempacar(p_base)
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
            return -md.kalman(mu, Phi, O0, O1, H, Zm, c, Y, S=S)
        except np.linalg.LinAlgError:
            return 1e10
    r = minimize(f, theta0, method="L-BFGS-B", options={"maxiter": 3000})
    return -r.fun, r.x, bool(r.success)


def ds(theta, spec):
    """Δs de la participación de inflación (R1 − R0) y varianzas por régimen."""
    O0, O1 = covarianzas(theta, spec)
    out = {}
    for t in PLAZOS:
        a, b = md.composicion(O0, t), md.composicion(O1, t)
        out[f"ds{t}"], out[f"v0_{t}"], out[f"v1_{t}"] = b[2] - a[2], a[0], b[0]
    return out


def ajuste_observado(spec):
    t0 = time.time()
    ll, th, ok = ajustar(md.Y_OBS, spec, theta_inicial(spec))
    return ll, th, ok, time.time() - t0


def theta_inicial(spec):
    x = np.load(DATOS / f"kalman_regimen_{spec}_params.npy")
    return np.r_[md.cov_a_chol(Om_base), x[len(p_base):]]


def replica(arg):
    spec, semilla, th_dgp = arg
    rng = np.random.default_rng(semilla)
    O0, O1 = covarianzas(th_dgp, spec)
    _, Y = md.simular(rng, mu, Phi, O0, O1, H, Zm, c, S)
    ll, th, ok = ajustar(Y, spec, th_dgp)
    d = ds(th, spec)
    return {"spec": spec, "semilla": semilla, "convergio": ok, **{k: v for k, v in d.items() if k.startswith("ds")}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=499)
    ap.add_argument("--semilla", type=int, default=6061)
    args = ap.parse_args()
    h = huella(md.Y_OBS, p_base, S, *[theta_inicial(s) for s in SPECS])
    obs, th_obs = {}, {}
    ajustes = mapa(ajuste_observado, SPECS, SPECS, DATOS / "parciales" / f"17_ajuste_{h}.pkl")
    for spec, (ll, th, ok, seg) in zip(SPECS, ajustes):
        th_obs[spec] = th
        obs[spec] = {"loglik": ll, "convergio": ok, **ds(th, spec)}
        np.save(DATOS / f"bootstrap_specs_theta_{spec}.npy", th)
        print(f"{spec}: loglik {ll:.1f} ({seg:.0f} s)", {k: round(v, 4) for k, v in obs[spec].items() if k.startswith("ds")})
    tareas = [(spec, args.semilla + 10_000 * i + r, th_obs[spec]) for i, spec in enumerate(SPECS) for r in range(args.reps)]
    t0 = time.time()
    sim = pd.DataFrame(mapa(replica, tareas, [t[:2] for t in tareas], DATOS / "parciales" / f"17_replicas_{h}.pkl"))
    sim.to_csv(DATOS / "bootstrap_specs_replicas.csv", index=False)
    print(f"{len(sim)} réplicas en {(time.time() - t0) / 60:.0f} min")
    res = {"replicas": args.reps, "tolerancia_eps": EPS}
    for spec in SPECS:
        g = sim[sim.spec == spec]
        verd = ds(th_obs[spec], spec)
        dev = np.column_stack([g[f"ds{t}"] - verd[f"ds{t}"] for t in PLAZOS])
        sesgo, sd = dev.mean(0), dev.std(0, ddof=1)
        q = np.quantile(np.abs((dev - sesgo) / sd).max(1), 0.95)
        o = obs[spec]
        ic = {t: (o[f"ds{t}"] - sesgo[i] - q * sd[i], o[f"ds{t}"] - sesgo[i] + q * sd[i]) for i, t in enumerate(PLAZOS)}
        d10 = dev[:, 2] - sesgo[2]
        ic90 = (o["ds10"] - sesgo[2] - np.quantile(d10, 0.95), o["ds10"] - sesgo[2] - np.quantile(d10, 0.05))
        equiv = bool(-EPS < ic90[0] and ic90[1] < EPS)
        cero = bool(ic[10][0] > 0 or ic[10][1] < 0)
        res[spec] = {"observado": o, "sesgo": dict(zip(map(str, PLAZOS), sesgo)), "q_simultaneo": q,
                     "ic_simultaneo_95": {str(t): ic[t] for t in PLAZOS}, "tost_90_10a": ic90,
                     "frac_convergio": g.convergio.mean(),
                     "veredicto_10a": "reasignación" if cero and not equiv else "composición estable" if equiv else "inconcluso"}
    (DATOS / "bootstrap_specs.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
