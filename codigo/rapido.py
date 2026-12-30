"""Verosimilitud del modelo ancla3 para muchos vectores de parámetros a la vez.

Da lo mismo que modelo.kalman con covarianza constante y sin datos faltantes; al evaluar
juntos todos los puntos del gradiente numérico, cada iteración cuesta unas 15 veces menos.
"""
import numpy as np
from scipy.optimize import minimize

import modelo as md


def loglik(Ps, Y):
    U = [md.desempacar(p) for p in Ps]; B, K, N = len(U), md.K, Y.shape[1]
    mu, Phi, Om, H, Z, c = (np.array([u[i] for u in U]) for i in range(6))
    x, P, I = mu.copy(), np.empty((B, K, K)), np.eye(K)
    for j in range(B):
        try:
            q = np.linalg.solve(np.eye(K * K) - np.kron(Phi[j], Phi[j]), Om[j].ravel()).reshape(K, K)
            P[j] = q if np.all(np.linalg.eigvalsh((q + q.T) / 2) > 0) else I * 10
        except np.linalg.LinAlgError:
            P[j] = I * 10
    PT = Phi.transpose(0, 2, 1); Hi = 1 / H; ZH = Z.transpose(0, 2, 1) * Hi[:, None, :]; ZHZ = ZH @ Z
    out, lH = np.zeros(B), np.log(H).sum(1)
    for t in range(len(Y)):
        if t:
            x = mu + (Phi @ (x - mu)[:, :, None])[:, :, 0]; P = Phi @ P @ PT + Om
        v = Y[t] - c - (Z @ x[:, :, None])[:, :, 0]
        M = I + P @ ZHZ; Pn = np.linalg.solve(M, P); s, ld = np.linalg.slogdet(M)
        w = (ZH @ v[:, :, None])[:, :, 0]; k = (Pn @ w[:, :, None])[:, :, 0]
        out -= 0.5 * (N * np.log(2 * np.pi) + lH + ld + (v * v * Hi).sum(1) - (w * k).sum(1))
        x = x + k; P = (Pn + Pn.transpose(0, 2, 1)) / 2
    return out


def ajustar_ancla3(Y, p0, maxiter=3000, h=1e-6):
    n = len(p0); D = np.vstack([np.zeros(n), h * np.eye(n), -h * np.eye(n)])

    def fg(p):
        try:
            with np.errstate(all="ignore"):
                l = loglik(p + D, Y)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros(n)
        return (-l[0], (l[n + 1:] - l[1:n + 1]) / (2 * h)) if np.all(np.isfinite(l)) else (1e10, np.zeros(n))
    # piso de 0,03 pb para la desviación de los errores de medición (evita la solución de borde H = 0)
    ih = md.K + md.K ** 2 + md.NCOV0
    cotas = [(-16.0, None) if ih <= j < ih + Y.shape[1] else (None, None) for j in range(n)]
    x, nit = np.asarray(p0, float), 0
    f_ant = np.inf
    while nit < maxiter:                              # reinicia la memoria de L-BFGS hasta que no mejore
        r = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=cotas, options={"maxiter": maxiter - nit, "maxcor": 30})
        nit += r.nit
        if r.fun <= f_ant:
            x = r.x
        if f_ant - r.fun < 1e-3:
            break
        f_ant = r.fun
    return x, -min(r.fun, f_ant), bool(r.success), nit


def pulir(Y, p0, maxiter=3000):
    """Ajuste final con el filtro compilado de rapido_var (menos ruido de redondeo que loglik)."""
    import rapido_var as rv

    def f(p):
        try:
            mu, Phi, Om, H, Z, c = md.desempacar(p)
            return -rv.kalman_var(mu, Phi, Om, H, Z, c, Y)
        except np.linalg.LinAlgError:
            return 1e10
    ih = md.K + md.K ** 2 + md.NCOV0
    cotas = [(-16.0, None) if ih <= j < ih + Y.shape[1] else (None, None) for j in range(len(p0))]
    r = minimize(f, p0, method="L-BFGS-B", bounds=cotas, options={"maxiter": maxiter, "maxfun": 400000})
    return r.x, -r.fun, bool(r.success), r.nit
