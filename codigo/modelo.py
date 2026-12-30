"""Modelo de espacio de estados conjunto nominal–UF (anclado en 3%), con la
opción de que la covarianza de los shocks cambie entre dos regímenes.

Lo usan 06_regimenes.py y 07_simulacion.py. Es el mismo modelo de
04_kalman_conjunto.py (--modelo ancla3), escrito como módulo importable.

Escalera de covarianzas (Ω₁ en el régimen S_t = 1; Ω₀ en S_t = 0):
  constante : Ω₁ = Ω₀
  escala    : Ω₁ = κ Ω₀                         (1 parámetro extra)
  bloque    : Ω₁ = D Ω₀ D, D = diag(d_R I₃, d_π I₃)  (2)
  factor    : Ω₁ = D Ω₀ D, D = diag(d₁..d₆)         (6)
  libre     : Ω₁ libre (Cholesky)                    (21)
"""
import numpy as np
import pandas as pd

from comun import DATOS, LAM_PI, LAM_R, PI_META, cargas_ns, leer_ceros, panel_mensual

K = 6
TRIL = np.tril_indices(K)
TU = [1, 2, 3, 4, 5, 10]
TN = [0.25, 0.5, 1, 2, 3, 4, 5, 10]
NREG = {"constante": 0, "escala": 1, "bloque": 2, "factor": 6, "libre": 21}
NCOV0 = len(TRIL[0])                       # 21 parámetros de Ω₀


def cargar_datos():
    zN, zU = leer_ceros()
    idx = zN.index
    m = panel_mensual().reindex(idx)
    Y = np.column_stack([zU[TU].values, zN[TN].values, m["IPC12_HIST"].values, m["TPM"].values])
    return idx, Y


IDX, Y_OBS = cargar_datos()
T_OBS, N = Y_OBS.shape
ZY = np.vstack([np.hstack([cargas_ns(TU, LAM_R), np.zeros((len(TU), 3))]),
                np.hstack([cargas_ns(TN, LAM_R), cargas_ns(TN, LAM_PI)])])
IGA0 = K + K * K + NCOV0 + N               # constante del IPC (fijada por el ancla)


def chol_a_cov(v):
    C = np.zeros((K, K))
    C[TRIL] = v
    C[np.diag_indices(K)] = np.exp(np.diag(C))
    return C @ C.T


def cov_a_chol(O):
    C = np.linalg.cholesky(O)
    C[np.diag_indices(K)] = np.log(np.diag(C))
    return C[TRIL]


def desempacar(p_ancla):
    """Vector de parámetros del modelo ancla3 (sin la constante del IPC) ->
    mu, Phi, Ω₀, H, Z (16x6), c (16)."""
    p = np.insert(p_ancla, IGA0, 0.0)
    i = 0
    mu = p[i:i + K]; i += K
    Phi = p[i:i + K * K].reshape(K, K); i += K * K
    Om0 = chol_a_cov(p[i:i + NCOV0]); i += NCOV0
    H = np.exp(p[i:i + N]); i += N
    ga = p[i:i + K + 1].copy(); i += K + 1
    gi = p[i:i + K + 1]
    ga[0] = PI_META - ga[1:] @ mu           # inflación de largo plazo = 3%
    Z = np.vstack([ZY, ga[1:], gi[1:]])
    c = np.r_[np.zeros(14), ga[0], gi[0]]
    return mu, Phi, Om0, H, Z, c


def omega1(Om0, spec, theta):
    if spec == "constante":
        return Om0
    if spec == "escala":
        return np.exp(theta[0]) * Om0
    if spec == "bloque":
        d = np.repeat(np.exp(theta[:2]), 3)
        return d[:, None] * Om0 * d[None, :]
    if spec == "factor":
        d = np.exp(theta[:6])
        return d[:, None] * Om0 * d[None, :]
    if spec == "libre":
        return chol_a_cov(theta)
    raise ValueError(spec)


def kalman(mu, Phi, Om0, Om1, H, Z, c, Y, S=None, suavizar=False):
    """Log-verosimilitud (y estados filtrado/suavizado). S[t]=1 usa Ω₁ en el shock de t."""
    T_ = len(Y)
    if S is None:
        S = np.zeros(T_, int)
    x = mu.copy()
    try:
        P = np.linalg.solve(np.eye(K * K) - np.kron(Phi, Phi), Om0.ravel()).reshape(K, K)
        if not np.all(np.linalg.eigvalsh((P + P.T) / 2) > 0):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        P = np.eye(K) * 10
    ll = 0.0
    xs, Ps, xp, Pp = [], [], [], []
    for t in range(T_):
        if t > 0:
            x = mu + Phi @ (x - mu)
            P = Phi @ P @ Phi.T + (Om1 if S[t] else Om0)
        xp.append(x); Pp.append(P)
        o = ~np.isnan(Y[t])
        Zt = Z[o]
        v = Y[t, o] - c[o] - Zt @ x
        Sv = Zt @ P @ Zt.T + np.diag(H[o])
        try:
            L = np.linalg.cholesky(Sv)
        except np.linalg.LinAlgError:
            return (-1e10, None) if suavizar else -1e10
        a = np.linalg.solve(L, v)
        ll += -0.5 * (o.sum() * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + a @ a)
        Kg = np.linalg.solve(Sv, Zt @ P).T
        x = x + Kg @ v
        P = P - Kg @ Zt @ P
        xs.append(x); Ps.append(P)
    if not suavizar:
        return ll
    xsm = [None] * T_
    xsm[-1] = xs[-1]
    for t in range(T_ - 2, -1, -1):
        J = Ps[t] @ Phi.T @ np.linalg.inv(Pp[t + 1])
        xsm[t] = xs[t] + J @ (xsm[t + 1] - xp[t + 1])
    return ll, (np.array(xs), np.array(xsm))


def simular(rng, mu, Phi, Om0, Om1, H, Z, c, S):
    """Simula factores y observaciones (16 series, sin datos faltantes)."""
    T_ = len(S)
    L0, L1 = np.linalg.cholesky(Om0), np.linalg.cholesky(Om1)
    P = np.linalg.solve(np.eye(K * K) - np.kron(Phi, Phi), Om0.ravel()).reshape(K, K)
    X = np.empty((T_, K))
    X[0] = mu + np.linalg.cholesky(P) @ rng.standard_normal(K)
    for t in range(1, T_):
        X[t] = mu + Phi @ (X[t - 1] - mu) + (L1 if S[t] else L0) @ rng.standard_normal(K)
    Y = c + X @ Z.T + rng.standard_normal((T_, len(c))) * np.sqrt(H)
    return X, Y


def cargas_nominal(tau):
    """Carga de la tasa nominal a plazo tau sobre los 6 factores y sus partes por bloque."""
    b = np.r_[cargas_ns(tau, LAM_R)[0], cargas_ns(tau, LAM_PI)[0]]
    return b, np.r_[b[:3], 0, 0, 0], np.r_[0, 0, 0, b[3:]]


def composicion(Om, tau):
    """(varianza a un paso en pb², participación real, participación inflación)."""
    b, bR, bP = cargas_nominal(tau)
    v = b @ Om @ b
    return v * 1e4, bR @ Om @ b / v, bP @ Om @ b / v


# ------------------------------------------------------------------ búsqueda rápida
# En la búsqueda de umbral la medición y la dinámica quedan fijas en el modelo
# ancla3, y las covarianzas se estiman sobre las innovaciones de los factores
# suavizados, e_t = x_t − μ − Φ(x_{t−1} − μ). Las formas cerradas hacen que cada
# ajuste tome milisegundos, lo que permite repetir la búsqueda en la simulación.
from scipy.optimize import minimize  # noqa: E402

NPAR = {"constante": 21, "escala": 22, "bloque": 23, "factor": 27, "libre": 42}


def innovaciones(xsm, mu, Phi):
    return xsm[1:] - mu - (xsm[:-1] - mu) @ Phi.T


def _ll_gauss(n, logdet, traza):
    return -0.5 * (n * K * np.log(2 * np.pi) + n * logdet + traza)


def ajustar_innov(E, S, spec):
    """MV de (Ω₀, Ω₁) sobre innovaciones E (n x 6) dado el régimen S (n). Devuelve ll, Ω₀, Ω₁."""
    n = len(E)
    if spec == "constante" or S is None:
        O = E.T @ E / n
        return _ll_gauss(n, np.linalg.slogdet(O)[1], n * K), O, O
    E0, E1 = E[S == 0], E[S == 1]
    n0, n1 = len(E0), len(E1)
    A0, A1 = E0.T @ E0, E1.T @ E1
    if spec == "libre":
        O0, O1 = A0 / n0, A1 / n1
        ll = _ll_gauss(n0, np.linalg.slogdet(O0)[1], n0 * K) + _ll_gauss(n1, np.linalg.slogdet(O1)[1], n1 * K)
        return ll, O0, O1
    expand = {"escala": lambda t: np.full(K, np.exp(t[0] / 2)),
              "bloque": lambda t: np.repeat(np.exp(t[:2]), 3),
              "factor": lambda t: np.exp(t[:6])}[spec]

    def negll(t):
        d = expand(t)
        O0 = (A0 + A1 / np.outer(d, d)) / n
        return -_ll_gauss(n, np.linalg.slogdet(O0)[1] + 2 * n1 / n * np.log(d).sum(), n * K)

    t0 = np.zeros({"escala": 1, "bloque": 2, "factor": 6}[spec])
    r = minimize(negll, t0, method="L-BFGS-B")
    d = expand(r.x)
    O0 = (A0 + A1 / np.outer(d, d)) / n
    return -r.fun, O0, d[:, None] * O0 * d[None, :]


def grilla_umbrales(z, pmin=20, pmax=80, paso=2.5):
    return np.unique(np.nanpercentile(z, np.arange(pmin, pmax + 1e-9, paso)))


def buscar_umbral(E, Z, spec="bloque", minimo=0.20):
    """Busca candidato y umbral por BIC (umbral cuenta como 1 parámetro). Incluye 'sin split'.

    E: innovaciones (n x 6); Z: DataFrame n x candidatos (ya rezagados).
    Devuelve dict con el ganador y la tabla de todos los ajustes.
    """
    n = len(E)
    ll0 = ajustar_innov(E, None, "constante")[0]
    bic0 = -2 * ll0 + NPAR["constante"] * np.log(n)
    filas = []
    for nombre in Z.columns:
        z = Z[nombre].values
        for c in grilla_umbrales(z):
            S = (z > c).astype(int)
            if min(S.mean(), 1 - S.mean()) < minimo - 1e-9:
                continue
            ll = ajustar_innov(E, S, spec)[0]
            filas.append((nombre, c, S.mean(), ll, -2 * ll + (NPAR[spec] + 1) * np.log(n)))
    tab = pd.DataFrame(filas, columns=["candidato", "umbral", "frac_regimen1", "loglik", "bic"])
    mejor = tab.loc[tab.bic.idxmin()]
    split = mejor.bic < bic0
    return {"split": bool(split), "candidato": mejor.candidato if split else None,
            "umbral": mejor.umbral if split else None, "bic_sin_split": bic0, "ll_sin_split": ll0,
            "bic_mejor": mejor.bic, "ll_mejor": mejor.loglik,
            "lr_sup": 2 * (tab.loglik.max() - ll0), "tabla": tab}


# ------------------------------------------------------------------ volatilidad condicional
# Σ_t = D_t Ω D_t con D_t = diag(√h_R,t I₃, √h_π,t I₃) (por bloque) o √h_t I₆ (escalar).
# h_{j,t+1} = (1 − α_j − β_j) + α_j q_{j,t} + β_j h_{j,t}  (media incondicional 1, así Ω es el nivel)
# q_{j,t} = E[η_j' Ω_jj⁻¹ η_j | I_t] / n_j, con E[η_t | I_t] = Σ_t Z' F_t⁻¹ v_t y
# Var(η_t | I_t) = Σ_t − Σ_t Z' F_t⁻¹ Z Σ_t (aproximación de Harvey, Ruiz y Sentana, 1992).
# EWMA: Σ_{t+1} = λ Σ_t + (1 − λ) E[η_t η_t' | I_t], con Σ_1 = Ω.
NGARCH = {"garch_s": 2, "garch_b": 4}
BLOQUES = [np.arange(3), np.arange(3, 6)]


def _logit_inv(x):
    return 1.0 / (1.0 + np.exp(-x))


def garch_ab(th, tipo):
    """Parámetros sin restricción -> (α, β) por bloque, con α + β < 0,999."""
    nb = 1 if tipo == "garch_s" else 2
    ab = []
    for j in range(nb):
        rho = 0.999 * _logit_inv(th[2 * j])
        a = rho * _logit_inv(th[2 * j + 1])
        ab.append((a, rho - a))
    return ab


def kalman_var(mu, Phi, Om, H, Z, c, Y, modo="const", theta=None, S=None, Om1=None,
               lam=0.97, pronostico=None, devolver_h=False, dvec=None):
    """Filtro de Kalman con covarianza de los shocks constante, por régimen, GARCH o EWMA.

    modo: "const", "regimen" (usa S y Om1), "garch_s", "garch_b", "ewma", "garch_reg".
    "garch_reg": GARCH escalar sobre una covarianza que cambia con el régimen,
      Σ_t = h_t D_t Ω D_t, con D_t = diag(dvec[t]) (dvec: T x 6, raíz de los multiplicadores);
      h_t se alimenta de las innovaciones estandarizadas por D_t Ω D_t, así h_t es la parte
      persistente común y D_t lo que agrega el régimen. Para pronóstico, pronostico = dvec del mes T.
    pronostico: si no es None, devuelve también la densidad predictiva de Y[T] dado Y[:T]
      (media y covarianza de las 16 series); para "regimen" pronostico = S del mes T.
    """
    T_ = len(Y)
    x = mu.copy()
    try:
        P = np.linalg.solve(np.eye(K * K) - np.kron(Phi, Phi), Om.ravel()).reshape(K, K)
        if not np.all(np.linalg.eigvalsh((P + P.T) / 2) > 0):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        P = np.eye(K) * 10
    if modo in NGARCH:
        ab = garch_ab(theta, modo)
        h = np.ones(len(ab))
        Oinv = [np.linalg.inv(Om)] if modo == "garch_s" else [np.linalg.inv(Om[np.ix_(b, b)]) for b in BLOQUES]
    elif modo == "garch_reg":
        ab = garch_ab(theta, "garch_s")
        h = np.ones(1)
    Sig_next = Om.copy()
    hs = []
    ll = 0.0
    for t in range(T_):
        if t > 0:
            if modo == "const":
                Sig = Om
            elif modo == "regimen":
                Sig = Om1 if S[t] else Om
            elif modo == "garch_reg":
                Omt = dvec[t][:, None] * Om * dvec[t][None, :]
                Sig = h[0] * Omt
            else:
                Sig = Sig_next
            x = mu + Phi @ (x - mu)
            P = Phi @ P @ Phi.T + Sig
        else:
            Sig = Om
        o = ~np.isnan(Y[t])
        Zt = Z[o]
        v = Y[t, o] - c[o] - Zt @ x
        F = Zt @ P @ Zt.T + np.diag(H[o])
        try:
            L = np.linalg.cholesky(F)
        except np.linalg.LinAlgError:
            return -1e10
        a = np.linalg.solve(L, v)
        ll += -0.5 * (o.sum() * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + a @ a)
        FinvZP = np.linalg.solve(F, Zt @ P)
        Fv = np.linalg.solve(F, v)
        x = x + P @ Zt.T @ Fv
        P = P - P @ Zt.T @ FinvZP
        if modo == "garch_reg":
            if t > 0:
                SZ = Sig @ Zt.T
                eta = SZ @ Fv
                V = Sig - SZ @ np.linalg.solve(F, SZ.T)
                Oi = np.linalg.inv(Omt)
                q = (eta @ Oi @ eta + np.trace(Oi @ V)) / K
                (aj, bj), = ab
                h = np.array([(1 - aj - bj) + aj * q + bj * h[0]])
            hs.append(h.copy())
        if modo in NGARCH or modo == "ewma":
            if t > 0:
                SZ = Sig @ Zt.T
                eta = SZ @ Fv
                V = Sig - SZ @ np.linalg.solve(F, SZ.T)
            else:
                eta, V = np.zeros(K), np.zeros((K, K))
            if modo == "ewma":
                Sig_next = lam * Sig + (1 - lam) * (np.outer(eta, eta) + V)
            else:
                if t > 0:
                    if modo == "garch_s":
                        q = [(eta @ Oinv[0] @ eta + np.trace(Oinv[0] @ V)) / K]
                    else:
                        q = [(eta[b] @ Oinv[j] @ eta[b] + np.trace(Oinv[j] @ V[np.ix_(b, b)])) / 3
                             for j, b in enumerate(BLOQUES)]
                    h = np.array([(1 - aj - bj) + aj * qj + bj * hj
                                  for (aj, bj), qj, hj in zip(ab, q, h)])
                d = np.full(K, np.sqrt(h[0])) if modo == "garch_s" else np.repeat(np.sqrt(h), 3)
                Sig_next = d[:, None] * Om * d[None, :]
                hs.append(h.copy())
    if pronostico is None:
        return (ll, np.array(hs)) if devolver_h else ll
    if modo == "const":
        Sig = Om
    elif modo == "regimen":
        Sig = Om1 if pronostico else Om
    elif modo == "garch_reg":
        dT = np.asarray(pronostico, float)
        Sig = h[0] * dT[:, None] * Om * dT[None, :]
    else:
        Sig = Sig_next
    xp = mu + Phi @ (x - mu)
    Pp = Phi @ P @ Phi.T + Sig
    return ll, c + Z @ xp, Z @ Pp @ Z.T + np.diag(H)


def parametros_ancla3():
    return np.load(DATOS / "kalman_ancla3_params.npy")
