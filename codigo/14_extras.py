"""Paso 14 (Hito 4): descomposición secundaria y robustez del modelo.

A. Descomposición secundaria de las tasas a 2, 5 y 10 años con el modelo ancla3
   (estados filtrados): expectativa de inflación promedio EI, expectativa de tasa
   real corta promedio ER (TPM esperada menos inflación esperada) y compensaciones
   residuales RC = real − ER, IC = compensación inflacionaria − EI.
B. Umbral con IPC rezagado dos meses (el IPC de un mes se publica a inicios del
   siguiente): búsqueda y composición con el estimador rápido.
C. Corrección de sesgo de Φ por bootstrap (Kilian, 1998) sobre los factores suavizados:
   persistencia corregida y participación de inflación en la varianza a 12 meses.
D. Benchmark con interceptos libres por plazo en la medición, que anidan el término
   de ajuste libre de arbitraje (AFNS) bajo volatilidad constante: modelo reestimado,
   búsqueda y composición.

Uso: python 14_extras.py
Salidas: datos/descomposicion_secundaria.csv, datos/robustez_modelo.csv,
         paper/figures/fig6_secondary.png
"""
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import modelo as md
from comun import DATOS, FIGS, LAM_PI, LAM_R, cargas_ns, candidatos, leer_ceros

P = md.parametros_ancla3()
mu, Phi, Om, H, Zm, c = md.desempacar(P)
ga, gi = Zm[14], Zm[15]                 # cargas del IPC y de la TPM sobre los factores
ga0, gi0 = c[14], c[15]
ZC = candidatos().reindex(md.IDX)


def caso_rapido(nombre, E, Zc):
    b = md.buscar_umbral(E, Zc.reset_index(drop=True), spec="bloque")
    tab = b["tabla"]; m = tab.loc[tab.bic.idxmin()]
    S = (Zc[m.candidato].values > m.umbral).astype(int)
    ll_e = md.ajustar_innov(E, S, "escala")[0]
    ll_b, O0, O1 = md.ajustar_innov(E, S, "bloque")
    fila = {"caso": nombre, "split": b["split"], "candidato": m.candidato, "umbral": m.umbral,
            "meses_r1": int(S.sum()), "lr_comp": 2 * (ll_b - ll_e),
            "razon_var_10a": md.composicion(O1, 10)[0] / md.composicion(O0, 10)[0]}
    for t in (2, 5, 10):
        fila[f"ds{t}"] = md.composicion(O1, t)[2] - md.composicion(O0, t)[2]
    return fila


def tarea_afns(_):
    """D: interceptos libres por plazo (14) en la medición de tasas."""
    Y = md.Y_OBS

    def f(x):
        try:
            mu_, Phi_, Om_, H_, Z_, c_ = md.desempacar(x[:len(P)])
            return -md.kalman(mu_, Phi_, Om_, Om_, H_, Z_, c_ + np.r_[x[len(P):], 0, 0], Y)
        except np.linalg.LinAlgError:
            return 1e10
    r = minimize(f, np.r_[P, np.zeros(14)], method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 400000})
    mu_, Phi_, Om_, H_, Z_, c_ = md.desempacar(r.x[:len(P)])
    c_ = c_ + np.r_[r.x[len(P):], 0, 0]
    _, (_, xsm) = md.kalman(mu_, Phi_, Om_, Om_, H_, Z_, c_, Y, suavizar=True)
    fila = caso_rapido("interceptos libres (AFNS)", md.innovaciones(xsm, mu_, Phi_), ZC.iloc[1:])
    fila.update({"loglik": -r.fun, "lr_vs_base": 2 * (-r.fun - md.kalman(mu, Phi, Om, Om, H, Zm, c, Y)),
                 "intercepto_max_pb": 100 * np.abs(r.x[len(P):]).max()})
    return fila


if __name__ == "__main__":
    pool = Pool(1)
    job_afns = pool.map_async(tarea_afns, [0])          # el ajuste largo corre en paralelo

    # ---------------- A. descomposición secundaria (estados filtrados)
    _, (xf, xsm) = md.kalman(mu, Phi, Om, Om, H, Zm, c, md.Y_OBS, suavizar=True)
    zN, zU = leer_ceros()
    H_MAX = 120
    Phis = [np.linalg.matrix_power(Phi, h) for h in range(1, H_MAX + 1)]
    dev = xf - mu
    Epi = np.array([ga0 + (mu + dev @ Ph.T) @ ga for Ph in Phis]).T      # T x 120: E_t[π12_{t+h}]
    Ei = np.array([gi0 + (mu + dev @ Ph.T) @ gi for Ph in Phis]).T       # E_t[TPM_{t+h}]
    filas, out = [], {}
    for tau in (2, 5, 10):
        n = 12 * tau
        # inflación anual esperada en los años 1..τ: E_t[π12_{t+12k}], promedio
        EI = Epi[:, [12 * k - 1 for k in range(1, tau + 1)]].mean(1)
        ER = (Ei[:, :n] - Epi[:, :n]).mean(1)                         # tasa real corta esperada promedio
        real = xf[:, :3] @ cargas_ns(tau, LAM_R)[0]
        infl = xf[:, 3:] @ cargas_ns(tau, LAM_PI)[0]
        out.update({f"EI_{tau}a": EI, f"ER_{tau}a": ER, f"RC_{tau}a": real - ER, f"IC_{tau}a": infl - EI,
                    f"real_{tau}a": real, f"infl_{tau}a": infl})
        filas.append({"plazo": tau, "EI_media": EI.mean(), "IC_media": (infl - EI).mean(),
                      "ER_media": ER.mean(), "RC_media": (real - ER).mean(),
                      "sd_EI": EI.std(), "sd_IC": (infl - EI).std(), "sd_ER": ER.std(), "sd_RC": (real - ER).std(),
                      "IC_2022": (infl - EI)[(md.IDX.year == 2022)].mean(), "EI_2022": EI[(md.IDX.year == 2022)].mean()})
    dsec = pd.DataFrame(out, index=md.IDX).rename_axis("date")
    dsec.to_csv(DATOS / "descomposicion_secundaria.csv")
    print("A. Descomposición secundaria (medias y desviaciones, %):")
    print(pd.DataFrame(filas).round(2).to_string(index=False))

    fig, ax = plt.subplots(2, 1, figsize=(7.08, 4.4), sharex=True, layout="constrained")
    ax[0].plot(md.IDX, dsec.infl_10a, color="0.1", lw=1.3, label="Inflation compensation")
    ax[0].plot(md.IDX, dsec.EI_10a, color="#b2182b", lw=1.2, ls="--", label="Expected inflation (EI)")
    ax[0].plot(md.IDX, dsec.IC_10a, color="0.5", lw=1.0, ls=":", label="Residual compensation (IC)")
    ax[0].set_title("a  10-year inflation compensation", loc="left"); ax[0].set_ylabel("Percent")
    ax[1].plot(md.IDX, dsec.real_10a, color="0.1", lw=1.3, label="Real block")
    ax[1].plot(md.IDX, dsec.ER_10a, color="#2166ac", lw=1.2, ls="--", label="Expected real short rate (ER)")
    ax[1].plot(md.IDX, dsec.RC_10a, color="0.5", lw=1.0, ls=":", label="Residual compensation (RC)")
    ax[1].set_title("b  10-year real block", loc="left"); ax[1].set_ylabel("Percent")
    for a in ax:
        a.axhline(0, color="0.8", lw=0.6)
        a.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
        a.spines[["top", "right"]].set_visible(False)
    ax[1].set_xlim(md.IDX.min(), md.IDX.max())
    ax[1].xaxis.set_major_locator(mdates.YearLocator(3)); ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(FIGS / "fig6_secondary.png", dpi=400, bbox_inches="tight"); plt.close(fig)

    # ---------------- B. IPC con dos meses de rezago
    E = md.innovaciones(xsm, mu, Phi)
    Z2 = ZC.copy(); Z2["ipc12"] = Z2["ipc12"].shift(1)
    Z2 = Z2.iloc[1:]                     # alineado con las innovaciones (el primer mes usa dic-2007)
    assert not Z2.isna().any().any()
    rob = [caso_rapido("IPC rezagado 2 meses", E, Z2)]

    # ---------------- C. corrección de sesgo de Φ (bootstrap de Kilian sobre factores suavizados)
    rng = np.random.default_rng(1998)
    X = xsm - xsm.mean(0)
    def var1(X):
        Ph = np.linalg.lstsq(X[:-1], X[1:], rcond=None)[0].T
        return Ph, X[1:] - X[:-1] @ Ph.T
    Ph_hat, U = var1(X)
    boots = []
    for _ in range(499):
        Xb = np.empty_like(X); Xb[0] = X[rng.integers(len(X))]
        Ub = U[rng.integers(len(U), size=len(U))]
        for t in range(1, len(X)):
            Xb[t] = Ph_hat @ Xb[t - 1] + Ub[t - 1]
        boots.append(var1(Xb - Xb.mean(0))[0])
    sesgo = np.mean(boots, 0) - Ph_hat
    Ph_bc = Ph_hat - sesgo
    k = 1.0                                       # escala de Kilian para mantener estacionariedad
    while np.abs(np.linalg.eigvals(Ph_bc)).max() >= 0.999 and k > 0:
        k -= 0.01; Ph_bc = Ph_hat - k * sesgo
    def share_h(Ph, O, tau, h=12):
        b, bR, bP = md.cargas_nominal(tau)
        V = sum(np.linalg.matrix_power(Ph, j) @ O @ np.linalg.matrix_power(Ph, j).T for j in range(h))
        return bP @ V @ b / (b @ V @ b)
    rob.append({"caso": "Φ corregido por sesgo (Kilian)",
                "max_eig_mle": np.abs(np.linalg.eigvals(Phi)).max(),
                "max_eig_ols": np.abs(np.linalg.eigvals(Ph_hat)).max(),
                "max_eig_corregido": np.abs(np.linalg.eigvals(Ph_bc)).max(),
                "share_infl_10a_h12_mle": share_h(Phi, Om, 10), "share_infl_10a_h12_corregido": share_h(Ph_bc, Om, 10),
                "share_infl_10a_h1": md.composicion(Om, 10)[2]})

    t0 = time.time()
    rob.append(job_afns.get()[0]); pool.close()
    res = pd.DataFrame(rob)
    res.to_csv(DATOS / "robustez_modelo.csv", index=False)
    pd.set_option("display.width", 250)
    print("B–D. Robustez del modelo:"); print(res.round(3).T.to_string())
