"""Paso 11 (Hito 3): volatilidad condicional escalar y por bloque, en muestra completa.

Misma base que 08: medición y dinámica fijas en el modelo ancla3, covarianzas por
(cuasi) máxima verosimilitud de Kalman. Para comparar en igualdad de condiciones
se reestiman también, con ese mismo estimador, la covarianza constante y los
regímenes de escala y escala por bloque en el split elegido por 06.

Uso: python 11_garch.py [--validar 100]
Salidas: datos/garch_resultados.csv, datos/garch_h.csv, datos/garch_params_<modelo>.npy,
         datos/garch_validacion.csv (con --validar)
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

mu, Phi, Om_base, H, Zm, c = md.desempacar(md.parametros_ancla3())
sel = json.loads((DATOS / "regimenes_seleccion.json").read_text())
z = candidatos().reindex(md.IDX)[sel["candidato_usado"]].values
S = np.r_[0, (z[1:] > sel["umbral"]).astype(int)]
TH0_GARCH = [np.log(0.9 / 0.099), np.log(0.1 / 0.9)]       # α + β ≈ 0,9, α ≈ 0,09


def negll(th, modo, Y, S_=None):
    try:
        O = md.chol_a_cov(th[:md.NCOV0])
        rest = th[md.NCOV0:]
        if modo == "const":
            return -md.kalman_var(mu, Phi, O, H, Zm, c, Y)
        if modo in ("escala", "bloque"):
            return -md.kalman_var(mu, Phi, O, H, Zm, c, Y, "regimen", S=S_, Om1=md.omega1(O, modo, rest))
        return -md.kalman_var(mu, Phi, O, H, Zm, c, Y, modo, theta=rest)
    except (np.linalg.LinAlgError, FloatingPointError):
        return 1e10


def theta0(modo, c0):
    extra = {"const": [], "escala": [np.log(4.0)], "bloque": [np.log(2.0)] * 2,
             "garch_s": TH0_GARCH, "garch_b": TH0_GARCH * 2}[modo]
    return np.r_[c0, extra]


def ajustar(modo, Y, S_=None, th_ini=None):
    th_ini = theta0(modo, md.cov_a_chol(Om_base)) if th_ini is None else th_ini
    r = minimize(negll, th_ini, args=(modo, Y, S_), method="L-BFGS-B", options={"maxiter": 3000})
    return -r.fun, r.x


def replica_validacion(arg):
    semilla, th_true = arg
    rng = np.random.default_rng(semilla)
    O = md.chol_a_cov(th_true[:md.NCOV0])
    ab = md.garch_ab(th_true[md.NCOV0:], "garch_b")
    # simulación con el mismo filtro de varianza aplicado a los shocks verdaderos
    T_ = md.T_OBS
    h = np.ones(2); X = np.empty((T_, md.K)); hs = []
    P0 = np.linalg.solve(np.eye(36) - np.kron(Phi, Phi), O.ravel()).reshape(6, 6)
    X[0] = mu + np.linalg.cholesky(P0) @ rng.standard_normal(6)
    Oi = [np.linalg.inv(O[np.ix_(b, b)]) for b in md.BLOQUES]
    for t in range(1, T_):
        d = np.repeat(np.sqrt(h), 3)
        eta = np.linalg.cholesky(d[:, None] * O * d[None, :]) @ rng.standard_normal(6)
        X[t] = mu + Phi @ (X[t - 1] - mu) + eta
        q = [eta[b] @ Oi[j] @ eta[b] / 3 for j, b in enumerate(md.BLOQUES)]
        h = np.array([(1 - a - b) + a * qq + b * hh for (a, b), qq, hh in zip(ab, q, h)])
        hs.append(h)
    Y = c + X @ Zm.T + rng.standard_normal((T_, len(c))) * np.sqrt(H)
    _, th = ajustar("garch_b", Y, th_ini=th_true)
    (aR, bR), (aP, bP) = md.garch_ab(th[md.NCOV0:], "garch_b")
    return {"semilla": semilla, "alfa_R": aR, "beta_R": bR, "alfa_pi": aP, "beta_pi": bP}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validar", type=int, default=0)
    args = ap.parse_args()
    Y = md.Y_OBS
    n = md.T_OBS
    filas, params = [], {}
    for modo in ["const", "escala", "bloque", "garch_s", "garch_b"]:
        t0 = time.time()
        ll, th = ajustar(modo, Y, S if modo in ("escala", "bloque") else None)
        params[modo] = th
        np.save(DATOS / f"garch_params_{modo}.npy", th)
        k = md.NCOV0 + {"const": 0, "escala": 2, "bloque": 3, "garch_s": 2, "garch_b": 4}[modo]   # umbral cuenta 1
        fila = {"modelo": modo, "loglik": ll, "parametros_cov": k, "bic_relativo": -2 * ll + k * np.log(n)}
        if modo in md.NGARCH:
            for j, (a, b) in enumerate(md.garch_ab(th[md.NCOV0:], modo)):
                nom = ["R", "pi"][j] if modo == "garch_b" else "comun"
                fila.update({f"alfa_{nom}": a, f"beta_{nom}": b})
        filas.append(fila)
        print(f"{modo}: loglik {ll:.1f} ({time.time() - t0:.0f} s)", {k_: round(v, 3) for k_, v in fila.items() if k_.startswith(("alfa", "beta"))})
    res = pd.DataFrame(filas)
    res.to_csv(DATOS / "garch_resultados.csv", index=False)

    # trayectorias de h (filtradas)
    hh = {}
    for modo in md.NGARCH:
        th = params[modo]
        _, h = md.kalman_var(mu, Phi, md.chol_a_cov(th[:md.NCOV0]), H, Zm, c, Y, modo,
                             theta=th[md.NCOV0:], devolver_h=True)
        cols = ["h_comun"] if modo == "garch_s" else ["h_R", "h_pi"]
        for i, cn in enumerate(cols):
            hh[f"{modo}_{cn}"] = np.r_[1.0, h[:, i]][:n]
    pd.DataFrame(hh, index=md.IDX).rename_axis("date").assign(regimen=S).to_csv(DATOS / "garch_h.csv")
    print(res.round(3).to_string(index=False))

    if args.validar:
        th_true = params["garch_b"]
        t0 = time.time()
        with Pool(os.cpu_count()) as pool:
            val = pd.DataFrame(pool.map(replica_validacion, [(9000 + r, th_true) for r in range(args.validar)]))
        val.to_csv(DATOS / "garch_validacion.csv", index=False)
        (aR, bR), (aP, bP) = md.garch_ab(th_true[md.NCOV0:], "garch_b")
        verdad = {"alfa_R": aR, "beta_R": bR, "alfa_pi": aP, "beta_pi": bP}
        print(f"Validación ({args.validar} réplicas, {time.time() - t0:.0f} s):")
        for k_, v in verdad.items():
            print(f"  {k_}: verdadero {v:.3f}, media {val[k_].mean():.3f}, mediana {val[k_].median():.3f}, sd {val[k_].std():.3f}")
