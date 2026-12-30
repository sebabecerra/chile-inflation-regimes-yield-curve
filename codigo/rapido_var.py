"""Versión compilada (numba) de modelo.kalman_var para estimar más rápido.

Al importarlo reemplaza modelo.kalman_var cuando solo se pide la verosimilitud y no faltan
datos; en los demás casos llama a la función original. Uso, sin cambiar los scripts:
    python rapido_var.py 12_pronosticos.py [argumentos]
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from numba import njit

import modelo as md

_original = md.kalman_var
MODOS = {"const": 0, "regimen": 1, "garch_s": 2, "garch_b": 3, "ewma": 4, "garch_reg": 5}


@njit(cache=True)
def _filtro(mu, Phi, Om, Om1, P0, Hd, Z, YC, modo, ab, S, dvec, lam):
    K, T, N = len(mu), YC.shape[0], YC.shape[1]
    ZT = np.ascontiguousarray(Z.T); PT = np.ascontiguousarray(Phi.T)
    x = mu.copy(); P = P0.copy(); Sn = Om.copy(); Sig = Om.copy(); h = np.ones(2)
    Oi = np.linalg.inv(Om); OiR = np.linalg.inv(np.ascontiguousarray(Om[:3, :3])); OiP = np.linalg.inv(np.ascontiguousarray(Om[3:, 3:]))
    ll = 0.0
    for t in range(T):
        if t > 0:
            if modo == 0:
                Sig = Om
            elif modo == 1:
                Sig = Om1 if S[t] else Om
            elif modo == 5:
                Sig = h[0] * Om * np.outer(dvec[t], dvec[t])
            else:
                Sig = Sn
            x = mu + Phi @ (x - mu)
            P = Phi @ P @ PT + Sig
        v = YC[t] - Z @ x
        A = Z @ P
        F = A @ ZT
        for i in range(N):
            F[i, i] += Hd[i]
        # Cholesky de F y sustitución hacia adelante de [v, A] y Z
        ld = 0.0
        for i in range(N):
            for j in range(i + 1):
                u = F[i, j]
                for m in range(j):
                    u -= F[i, m] * F[j, m]
                if i == j:
                    if not u > 0:
                        return -1e10
                    F[i, i] = np.sqrt(u); ld += 2 * np.log(F[i, i])
                else:
                    F[i, j] = u / F[j, j]
        a = v.copy(); B1 = A.copy(); B2 = Z.copy()
        for i in range(N):
            for m in range(i):
                a[i] -= F[i, m] * a[m]
                for j in range(K):
                    B1[i, j] -= F[i, m] * B1[m, j]
                    B2[i, j] -= F[i, m] * B2[m, j]
            a[i] /= F[i, i]
            for j in range(K):
                B1[i, j] /= F[i, i]; B2[i, j] /= F[i, i]
        ll -= 0.5 * (N * np.log(2 * np.pi) + ld + (a * a).sum())
        k = B1.T @ a; Pn = P - B1.T @ B1
        x = x + k; P = Pn
        if modo == 4 and t == 0:
            Sn = lam * Om
        if modo >= 2 and t > 0:
            eta = Sig @ (B2.T @ a)
            V = Sig - Sig @ (B2.T @ B2) @ Sig
            B = V + np.outer(eta, eta)
            if modo == 4:
                Sn = lam * Sig + (1 - lam) * B
            elif modo == 3:
                h[0] = (1 - ab[0, 0] - ab[0, 1]) + ab[0, 0] * (OiR * B[:3, :3]).sum() / 3 + ab[0, 1] * h[0]
                h[1] = (1 - ab[1, 0] - ab[1, 1]) + ab[1, 0] * (OiP * B[3:, 3:]).sum() / 3 + ab[1, 1] * h[1]
            else:
                if modo == 5:
                    B = B / np.outer(dvec[t], dvec[t])
                h[0] = (1 - ab[0, 0] - ab[0, 1]) + ab[0, 0] * (Oi * B).sum() / K + ab[0, 1] * h[0]
            if modo == 2:
                Sn = h[0] * Om
            elif modo == 3:
                d = np.ones(K); d[:3] = np.sqrt(h[0]); d[3:] = np.sqrt(h[1])
                Sn = Om * np.outer(d, d)
    return ll


def kalman_var(mu, Phi, Om, H, Z, c, Y, modo="const", theta=None, S=None, Om1=None, lam=0.97,
               pronostico=None, devolver_h=False, dvec=None):
    if pronostico is not None or devolver_h or np.isnan(Y).any():
        return _original(mu, Phi, Om, H, Z, c, Y, modo, theta, S, Om1, lam, pronostico, devolver_h, dvec)
    K, T = len(mu), len(Y)
    if not (np.all(np.isfinite(Om)) and np.all(H > 0)):
        return -1e10
    try:
        P = np.linalg.solve(np.eye(K * K) - np.kron(Phi, Phi), Om.ravel()).reshape(K, K)
        if not np.all(np.linalg.eigvalsh((P + P.T) / 2) > 0):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        P = np.eye(K) * 10
    ab = np.zeros((2, 2))
    if modo in ("garch_s", "garch_b", "garch_reg"):
        g = np.array(md.garch_ab(theta, "garch_s" if modo == "garch_reg" else modo), float); ab[:len(g)] = g
    r = _filtro(*(np.ascontiguousarray(a, float) for a in (mu, Phi, Om, Om if Om1 is None else Om1, P)), np.ascontiguousarray(H),
                np.ascontiguousarray(Z), np.ascontiguousarray(Y - c), MODOS[modo], ab,
                np.zeros(T, np.int64) if S is None else np.asarray(S).astype(np.int64),
                np.ones((T, K)) if dvec is None else np.ascontiguousarray(dvec, float), lam)
    return float(r) if np.isfinite(r) else -1e10


md.kalman_var = kalman_var

if __name__ == "__main__":
    import runpy
    sys.modules["rapido_var"] = sys.modules["__main__"]
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
