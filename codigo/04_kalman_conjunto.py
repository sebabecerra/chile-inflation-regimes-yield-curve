"""Paso 4: modelo conjunto nominal–UF con filtro de Kalman (covarianza constante).

Estado (6 factores): nivel, pendiente y curvatura del bloque real (UF) y del
bloque de compensación inflacionaria. Dinámica VAR(1).
Medición:
  * tasas cero UF (1, 2, 3, 4, 5, 10 años)       = bloque real
  * tasas cero nominales (3m a 10 años)          = bloque real + bloque inflación
  * IPC a 12 meses (serie histórica F074.IPC.IND.Z.EP09.C.M, completa desde 2008) y TPM:
    anclas con cargas libres
Estimación por máxima verosimilitud (L-BFGS-B), suavizado RTS.

Modelos:
  libre  : sin restricción sobre la inflación esperada de largo plazo
  ancla3 : media de largo plazo de la inflación (IPC) fijada en 3% (meta BCCh)

Uso:
  python 04_kalman_conjunto.py --modelo ancla3            # usa parámetros guardados
  python 04_kalman_conjunto.py --modelo ancla3 --estimar  # reestima (~15-20 min)

Entradas: datos/zero_curves_monthly.csv, datos/ns_factors_monthly.csv, datos/bcch_series.csv
Salidas : datos/kalman_<modelo>_params.npy, datos/kalman_<modelo>_factores.csv,
          datos/kalman_<modelo>_expectativas.csv, datos/kalman_<modelo>_resultados.txt
"""
import argparse
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from comun import DATOS, LAM_PI, LAM_R, PI_META, cargas_ns, leer_ceros, panel_mensual

ap = argparse.ArgumentParser()
ap.add_argument("--modelo", choices=["libre", "ancla3"], default="ancla3")
ap.add_argument("--estimar", action="store_true", help="reestimar en vez de usar los parámetros guardados")
args = ap.parse_args()

# ---------------------------------------------------------------- datos
TU = [1, 2, 3, 4, 5, 10]
TN = [0.25, 0.5, 1, 2, 3, 4, 5, 10]
zN, zU = leer_ceros()
idx = zN.index
m = panel_mensual().reindex(idx)
cpi, tpm = m["IPC12_HIST"].values, m["TPM"].values
Y = np.column_stack([zU[TU].values, zN[TN].values, cpi, tpm])
T_, N = Y.shape
k = 6
nombres = [f"UF {t}a" for t in TU] + [f"Nom {t}a" for t in TN] + ["IPC 12m", "TPM"]

Zy = np.vstack([np.hstack([cargas_ns(TU, LAM_R), np.zeros((len(TU), 3))]),
                np.hstack([cargas_ns(TN, LAM_R), cargas_ns(TN, LAM_PI)])])
tril = np.tril_indices(k)


# ---------------------------------------------------------------- parámetros
def unpack(p):
    i = 0
    mu = p[i:i + k]; i += k
    Phi = p[i:i + k * k].reshape(k, k); i += k * k
    C = np.zeros((k, k)); C[tril] = p[i:i + len(tril[0])]; i += len(tril[0])
    C[np.diag_indices(k)] = np.exp(np.diag(C))          # diagonal en log
    h = p[i:i + N]; i += N                              # log varianzas de medición
    ga = p[i:i + k + 1]; i += k + 1                     # carga del IPC (constante + 6)
    gi = p[i:i + k + 1]                                 # carga de la TPM
    return mu, Phi, C, h, ga, gi


def pack(mu, Phi, C, h, ga, gi):
    Cl = C.copy(); Cl[np.diag_indices(k)] = np.log(np.diag(C))
    return np.r_[mu, Phi.ravel(), Cl[tril], h, ga, gi]


IGA0 = k + k * k + len(tril[0]) + N                     # posición de la constante del IPC


def completar(p):
    """En el modelo ancla3 la constante del IPC no es libre: se fija para que la
    inflación de largo plazo (constante + cargas · media de los factores) sea 3%."""
    if args.modelo == "libre":
        return p
    p = np.insert(p, IGA0, 0.0)
    mu, _, _, _, ga, _ = unpack(p)
    p[IGA0] = PI_META - ga[1:] @ mu
    return p


def valores_iniciales():
    F0 = pd.read_csv(DATOS / "ns_factors_monthly.csv", index_col=0).values
    A = np.column_stack([np.ones(T_), F0])
    ok = ~np.isnan(cpi)
    ga = np.linalg.lstsq(A[ok], cpi[ok], rcond=None)[0]
    gi = np.linalg.lstsq(A, tpm, rcond=None)[0]
    mu = F0.mean(0)
    Xc = F0 - mu
    Phi = np.linalg.lstsq(Xc[:-1], Xc[1:], rcond=None)[0].T
    C = np.linalg.cholesky(np.cov((Xc[1:] - Xc[:-1] @ Phi.T).T))
    h = np.r_[np.full(14, np.log(0.05 ** 2)), np.log(np.nanvar(cpi - A @ ga)), np.log(np.var(tpm - A @ gi))]
    p = pack(mu, Phi, C, h, ga, gi)
    return p if args.modelo == "libre" else np.delete(p, IGA0)


# ---------------------------------------------------------------- filtro y suavizador
def kalman(p, suavizar=False):
    mu, Phi, C, h, ga, gi = unpack(completar(p))
    Om = C @ C.T
    Z = np.vstack([Zy, ga[1:], gi[1:]])
    c = np.r_[np.zeros(14), ga[0], gi[0]]
    H = np.exp(h)
    x = mu.copy()
    try:   # varianza incondicional como condición inicial
        P = np.linalg.solve(np.eye(k * k) - np.kron(Phi, Phi), Om.ravel()).reshape(k, k)
        if not np.all(np.linalg.eigvalsh((P + P.T) / 2) > 0):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        P = np.eye(k) * 10
    ll = 0.0
    xs, Ps, xp, Pp = [], [], [], []
    for t in range(T_):
        if t > 0:
            x = mu + Phi @ (x - mu)
            P = Phi @ P @ Phi.T + Om
        xp.append(x.copy()); Pp.append(P.copy())
        o = ~np.isnan(Y[t])
        Zt = Z[o]
        v = Y[t, o] - c[o] - Zt @ x
        S = Zt @ P @ Zt.T + np.diag(H[o])
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return (-1e10, None) if suavizar else -1e10
        a = np.linalg.solve(L, v)
        ll += -0.5 * (o.sum() * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + a @ a)
        K = P @ Zt.T @ np.linalg.inv(S)
        x = x + K @ v
        P = P - K @ Zt @ P
        xs.append(x.copy()); Ps.append(P.copy())
    if not suavizar:
        return ll
    xsm = [None] * T_
    xsm[-1] = xs[-1]
    for t in range(T_ - 2, -1, -1):                     # Rauch–Tung–Striebel
        J = Ps[t] @ Phi.T @ np.linalg.inv(Pp[t + 1])
        xsm[t] = xs[t] + J @ (xsm[t + 1] - xp[t + 1])
    return ll, (np.array(xs), np.array(xsm))


# ---------------------------------------------------------------- estimación
archivo = DATOS / f"kalman_{args.modelo}_params.npy"
if args.estimar or not archivo.exists():
    p0 = valores_iniciales()
    print(f"Estimando modelo {args.modelo} ({len(p0)} parámetros); log-verosimilitud inicial {kalman(p0):.1f}")
    t0 = time.time()
    res = minimize(lambda p: -kalman(p), p0, method="L-BFGS-B",
                   options={"maxiter": 3000, "maxfun": 400000})
    np.save(archivo, res.x)
    print(f"{res.message} | {res.nit} iteraciones | {time.time() - t0:.0f} s")
p_hat = np.load(archivo)

# ---------------------------------------------------------------- resultados
ll, (xf, xsm) = kalman(p_hat, suavizar=True)
mu, Phi, C, h, ga, gi = unpack(completar(p_hat))
Om = C @ C.T
Z = np.vstack([Zy, ga[1:], gi[1:]])
ajuste = xsm @ Z.T + np.r_[np.zeros(14), ga[0], gi[0]]
rmse = np.sqrt(np.nanmean((Y - ajuste) ** 2, axis=0))

out = [f"Modelo {args.modelo}: log-verosimilitud {ll:.1f}, {len(p_hat)} parámetros, {T_} meses "
       f"({idx[0]:%Y-%m} a {idx[-1]:%Y-%m})"]
out.append("RMSE (pb tasas; pp IPC y TPM): " + ", ".join(
    f"{n} {r * 100:.1f}" if i < 14 else f"{n} {r:.2f}" for i, (n, r) in enumerate(zip(nombres, rmse))))
out.append(f"Máx |autovalor| de Phi {np.abs(np.linalg.eigvals(Phi)).max():.3f}; AR(1) propios "
           + ", ".join(f"{v:.3f}" for v in np.diag(Phi)))
out.append(f"Inflación de largo plazo implícita: {ga[0] + ga[1:] @ mu:.2f}%")

b = Zy[-1]                                               # tasa nominal a 10 años
bR, bP = np.r_[b[:3], 0, 0, 0], np.r_[0, 0, 0, b[3:]]
v = b @ Om @ b
out.append(f"Varianza 10a a un paso {v * 1e4:.0f} pb²: real {bR @ Om @ b / v:.2f}, "
           f"inflación {bP @ Om @ b / v:.2f}")

cols = ["L_R", "S_R", "C_R", "L_pi", "S_pi", "C_pi"]
pd.DataFrame(xsm, index=idx, columns=cols).rename_axis("date").to_csv(DATOS / f"kalman_{args.modelo}_factores.csv")


def inflacion_esperada(h_meses):
    """Inflación 12m esperada h meses adelante, con el estado filtrado (info en t)."""
    Ph = np.linalg.matrix_power(Phi, h_meses)
    return ga[0] + (mu + (xf - mu) @ Ph.T) @ ga[1:]


esp = pd.DataFrame({"modelo_11m": inflacion_esperada(11), "modelo_23m": inflacion_esperada(23)}, index=idx)
for h_meses, col in [(11, "EEE_11M"), (23, "EEE_23M")]:
    if col not in m:
        out.append(f"Validación EEE {h_meses}m: falta {col} en bcch_series.csv (correr el notebook 01)")
        continue
    esp[f"eee_{h_meses}m"] = m[col].values
    j = esp[[f"modelo_{h_meses}m", f"eee_{h_meses}m"]].dropna()
    d = j.iloc[:, 0] - j.iloc[:, 1]
    out.append(f"Validación EEE {h_meses}m: corr {j.corr().iloc[0, 1]:.2f}, media modelo {j.iloc[:, 0].mean():.2f}, "
               f"media EEE {j.iloc[:, 1].mean():.2f}, sesgo {d.mean():+.2f} pp, RMSE {np.sqrt((d ** 2).mean()):.2f} pp")
esp.rename_axis("date").to_csv(DATOS / f"kalman_{args.modelo}_expectativas.csv")

texto = "\n".join(out)
(DATOS / f"kalman_{args.modelo}_resultados.txt").write_text(texto + "\n", encoding="utf-8")
print(texto)
