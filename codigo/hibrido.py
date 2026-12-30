"""Filtro de Kalman del modelo híbrido (GARCH escalar x régimen), compilado y con medición colapsada.

Mismo modelo y misma verosimilitud que modelo.kalman_var(modo="garch_reg"). Como la medición
(Z, c, H) no cambia, las 16 series se resumen sin pérdida en 6 (Jungbacker y Koopman, 2015):
    y*_t = R Z'H^-1 (Y_t - c),   R = (Z'H^-1 Z)^-1,   y*_t = x_t + e_t, e_t ~ N(0, R)
y la verosimilitud difiere solo en una constante que no depende de los parámetros de covarianza.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from numba import njit
from scipy.optimize import minimize

K = 6
TRI = np.tril_indices(K)


class Base:
    """Medición y dinámica fijas."""
    def __init__(self, mu, Phi, Om, H, Z, c):
        self.mu, self.Phi, self.Om, self.H, self.Z, self.c = (np.ascontiguousarray(a, float) for a in (mu, Phi, Om, H, Z, c))
        A = (Z.T / H) @ Z
        self.R = np.linalg.inv(A); self.R = np.ascontiguousarray((self.R + self.R.T) / 2)
        self.W = self.R @ (Z.T / H)
        self.ldH, self.ldR = np.log(H).sum(), np.linalg.slogdet(self.R)[1]
        self.IKP = np.ascontiguousarray(np.linalg.inv(np.eye(K * K) - np.kron(Phi, Phi)))

    def colapsar(self, Y):
        V = Y - self.c
        ys = V @ self.W.T
        r = V - ys @ self.Z.T
        n = len(self.H)
        cte = -0.5 * (len(Y) * ((n - K) * np.log(2 * np.pi) + self.ldH - self.ldR) + (r * r / self.H).sum())
        return np.ascontiguousarray(ys), cte


@njit(cache=True, fastmath=False)
def _chol(F, L):
    ld = 0.0
    for i in range(6):
        for j in range(i + 1):
            u = F[i, j]
            for m in range(j):
                u -= L[i, m] * L[j, m]
            if i == j:
                if not u > 0:
                    return np.nan
                L[i, i] = np.sqrt(u); ld += np.log(L[i, i])
            else:
                L[i, j] = u / L[j, j]
    return 2 * ld


@njit(cache=True)
def _inv_chol(L, G):
    """G = inversa de (L L')."""
    Li = np.zeros((6, 6))
    for j in range(6):
        Li[j, j] = 1 / L[j, j]
        for i in range(j + 1, 6):
            s = 0.0
            for m in range(j, i):
                s -= L[i, m] * Li[m, j]
            Li[i, j] = s / L[i, i]
    for i in range(6):
        for j in range(i + 1):
            s = 0.0
            for m in range(i, 6):
                s += Li[m, i] * Li[m, j]
            G[i, j] = s; G[j, i] = s


@njit(cache=True)
def filtro(th, mu, Phi, R, IKP, ys, S, bloque, Hs, simular, eps, e0, em, LR):
    """Log-verosimilitud colapsada. th: 21 Cholesky, 2 GARCH, 0/1/2+ delta (por columna de S).
    S: T x m. bloque=1: deltas (R, pi) para la única columna de S.
    simular=1: genera ys con la regla filtrada (eps: T x 6 choques; e0 estado inicial; em medición)."""
    T = ys.shape[0]; m = S.shape[1]
    C = np.zeros((6, 6)); k = 0
    for i in range(6):
        for j in range(i + 1):
            C[i, j] = np.exp(th[k]) if i == j else th[k]
            k += 1
    Om = C @ C.T
    rho = 0.999 / (1 + np.exp(-th[21])); a = rho / (1 + np.exp(-th[22])); b = rho - a
    Oi = np.zeros((6, 6)); _inv_chol(C, Oi)
    P = np.ascontiguousarray(IKP @ np.ascontiguousarray(Om).reshape(36)).reshape(6, 6).copy()
    L = np.zeros((6, 6)); G = np.zeros((6, 6))
    if np.isnan(_chol(P, L)):
        P = np.eye(6) * 10
    x = mu.copy(); X = mu.copy()
    if simular:
        _chol(P, L); X = mu + L @ e0
    PT = Phi.T.copy(); h = 1.0; ll = 0.0
    Sig = np.empty((6, 6)); F = np.empty((6, 6)); d = np.ones(6); d2 = np.ones(6)
    for t in range(T):
        if t > 0:
            if bloque:
                for i in range(3):
                    d[i] = np.exp(th[23] * S[t, 0] / 2); d[i + 3] = np.exp(th[24] * S[t, 0] / 2)
            else:
                s = 0.0
                for j in range(m):
                    s += th[23 + j] * S[t, j]
                s = np.exp(s / 2)
                for i in range(6):
                    d[i] = s
            for i in range(6):
                for j in range(6):
                    Sig[i, j] = h * Om[i, j] * d[i] * d[j]
            Hs[t] = h
            x = mu + Phi @ (x - mu)
            P = Phi @ P @ PT + Sig
            if simular:
                u = C @ eps[t]
                X = mu + Phi @ (X - mu) + np.sqrt(h) * d * u
        if simular:
            ys[t] = X + LR @ em[t]
        for i in range(6):
            for j in range(6):
                F[i, j] = P[i, j] + R[i, j]
        ld = _chol(F, L)
        if np.isnan(ld):
            return -1e10
        _inv_chol(L, G)
        v = ys[t] - x
        w = G @ v
        ll -= 0.5 * (6 * np.log(2 * np.pi) + ld + (v * w).sum())
        x = x + P @ w
        PG = P @ G
        P = P - PG @ P
        for i in range(6):
            for j in range(i):
                P[i, j] = P[j, i] = 0.5 * (P[i, j] + P[j, i])
        if t > 0:
            # q = tr[(Sig)^-1 h (eta eta' + V)]/6 ; eta = Sig w, V = Sig - Sig G Sig
            # tr(Sig^-1 V) = 6 - tr(G Sig);  eta' Sig^-1 eta = w' Sig w
            q = 0.0
            for i in range(6):
                for j in range(6):
                    q += (w[i] * w[j] - G[i, j]) * Sig[i, j]
            h = (1 - a - b) + a * h * (1 + q / 6) + b * h
            if not h > 0:
                return -1e10
    return ll


VAC = np.zeros((1, 6)); V6 = np.zeros(6)


def ll(th, B, ys, S, bloque=0, Hs=None):
    Hs = np.ones(len(ys)) if Hs is None else Hs
    return filtro(th, B.mu, B.Phi, B.R, B.IKP, ys, S, bloque, Hs, 0, VAC, V6, VAC, B.R)


@njit(cache=True)
def _fg(th, h, mu, Phi, R, IKP, ys, S, bloque, act):
    Hs = np.ones(ys.shape[0]); V = np.zeros((1, 6)); v6 = np.zeros(6)
    f = -filtro(th, mu, Phi, R, IKP, ys, S, bloque, Hs, 0, V, v6, V, R)
    g = np.zeros(len(th)); t2 = th.copy()
    for i in range(len(th)):
        if act[i]:
            t2[i] = th[i] + h; f1 = -filtro(t2, mu, Phi, R, IKP, ys, S, bloque, Hs, 0, V, v6, V, R)
            t2[i] = th[i] - h; f0 = -filtro(t2, mu, Phi, R, IKP, ys, S, bloque, Hs, 0, V, v6, V, R)
            t2[i] = th[i]; g[i] = (f1 - f0) / (2 * h)
    return f, g


# ---------------------------------------------------------------- versión por lotes en C
import ctypes
import subprocess
from pathlib import Path

_aqui = Path(__file__).resolve().parent
_so = _aqui / "hibrido_lote.so"
if not _so.exists():
    subprocess.run(["cc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", str(_aqui / "hibrido_lote.c"), "-o", str(_so), "-lm"], check=True)
_lib = ctypes.CDLL(str(_so))
_p = lambda a: a.ctypes.data_as(ctypes.c_void_p)


def fg(th, B, ys, S, bloque=0, h=1e-4, peso=None):
    """(-ll, -gradiente) colapsados."""
    g = np.empty(len(th) + 1); th = np.ascontiguousarray(th, float)
    peso = np.ones(len(ys)) if peso is None else peso
    _lib.fg(_p(th), len(th), ctypes.c_double(h), S.shape[1], bloque, len(ys), _p(B.mu), _p(B.Phi), _p(B.R), _p(B.IKP), _p(ys), _p(S), _p(peso), _p(g))
    return (-g[-1], -g[:-1]) if np.all(np.isfinite(g)) else (1e10, np.zeros(len(th)))


def ajustar(B, ys, S, th0, bloque=0, Hi=None, peso=None, gtol=2e-2):
    """Máximo de la verosimilitud. Hi: inversa inicial del hessiano (acelera el arranque en caliente)."""
    f = lambda t: fg(t, B, ys, S, bloque, peso=peso)
    if Hi is not None:
        w, V = np.linalg.eigh((Hi + Hi.T) / 2); Hi = (V * np.clip(w, 1e-7, 10)) @ V.T; Hi = (Hi + Hi.T) / 2
    r = minimize(f, th0, jac=True, method="BFGS", options={"gtol": gtol, "maxiter": 400, **({} if Hi is None else {"hess_inv0": Hi})})
    return -r.fun, r.x, r.hess_inv


def ampliar(Hi, m=1, v=0.05):
    H = np.zeros((len(Hi) + m,) * 2); H[:len(Hi), :len(Hi)] = (Hi + Hi.T) / 2; H[range(len(Hi), len(H)), range(len(Hi), len(H))] = v
    return H


def grilla(z, minimo=0.20):
    """Cortes en percentiles minimo..1-minimo de a 2,5, con al menos `minimo` de los meses a cada lado."""
    g = np.unique(np.nanpercentile(z, np.arange(100 * minimo, 100 * (1 - minimo) + 1e-9, 2.5)))
    return [u for u in g if minimo - 1e-9 <= (z > u).mean() <= 1 - minimo + 1e-9]


def buscar(B, ys, Z, nombres, a0, base=None, minimo=0.20, peso=None):
    """Agrega un indicador 1{z > corte} al modelo a0 = (ll, th, Hi). Z: T-1 filas (choques de t = 1..T-1).
    base: indicadores ya incluidos (T x m). Devuelve tabla [(variable, corte, fracción, ll, theta)]."""
    T = len(ys); vale = np.ones(T - 1, bool) if peso is None else peso[1:] > 0
    H0 = ampliar(a0[2]); fil = []
    for nm in nombres:
        z = Z[nm]; th, Hi, vistos = np.r_[a0[1], 0.3], H0, {}
        for u in grilla(z[vale], minimo):
            s = np.r_[0.0, (z > u)]; c = s.tobytes()
            if c not in vistos:                     # cortes que dan el mismo régimen
                S = np.ascontiguousarray(s[:, None] if base is None else np.column_stack([base, s]))
                l, th, Hi = ajustar(B, ys, S, th, 0, Hi, peso)
                vistos[c] = (l, th)
            fil.append((nm, u, s[1:][vale].mean(), *vistos[c]))
    return fil


def nulo(B, ys, th0, S=None, peso=None):
    S = np.zeros((len(ys), 0)) if S is None else S
    a = ajustar(B, ys, S, th0, peso=peso)
    return ajustar(B, ys, S, a[1], 0, a[2], peso, 1e-3)


def simular(rng, B, th, S):
    """16 series con la covarianza h_t exp(S delta) Omega; h_t sigue la regla de innovaciones filtradas."""
    T = len(S); u = rng.standard_normal((T, len(B.H))) * np.sqrt(B.H); em = np.ascontiguousarray(u @ B.W.T)
    ys = np.zeros((T, K))
    filtro(np.ascontiguousarray(th), B.mu, B.Phi, B.R, B.IKP, ys, np.ascontiguousarray(S, float), 0, np.ones(T), 1,
           rng.standard_normal((T, K)), rng.standard_normal(K), em, np.eye(K))
    return B.c + (ys - em) @ B.Z.T + u
