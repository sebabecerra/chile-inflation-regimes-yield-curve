"""Paso 36: control del optimizador de 33. Datos: 20 puntos de partida al azar para H0 y para el mejor corte.
Réplicas: en 20, se afina el mejor corte y H0 desde 5 puntos y se compara el LR máximo."""
import importlib.util
import numpy as np
import hibrido as hb, modelo as md
from comun import CODIGO, DATOS
s = importlib.util.spec_from_file_location("g33", CODIGO / "33_busqueda_garch.py"); g = importlib.util.module_from_spec(s); s.loader.exec_module(g)
rng = np.random.default_rng(5); t0 = np.load(DATOS / "busqueda_garch_base_theta0.npy"); t1 = np.load(DATOS / "busqueda_garch_base_theta1.npy")
ys, cte = g.B.colapsar(md.Y_OBS); S0 = np.zeros((md.T_OBS, 0)); S1 = np.r_[0.0, g.ZC.ipc12.values > 4.4][:, None]
for nm, S, t in (("H0", S0, t0), ("IPC>4,4", S1, t1)):
    l = [hb.ajustar(g.B, ys, S, t + rng.normal(size=len(t)) * .3, gtol=1e-3)[0] + cte for _ in range(20)]
    print(nm, "guardado", round(hb.fg(t, g.B, ys, S)[0] * -1 + cte, 4), "máx", round(max(l), 4), "cerca del máx", sum(x > max(l) - .05 for x in l), "de 20; otros", np.round(sorted(l)[:4], 1))
dif = []
c = g.config("base")
for r in range(20):
    q = np.random.default_rng([33000, r]); Y = hb.simular(q, g.B, t0, S0); Z = g.historias(q, Y, c, "base"); a0, fil, _, _ = g.estimar(Y, Z, c, t0)
    m = max(fil, key=lambda x: x[3]); y, _ = g.B.colapsar(Y); S = np.r_[0.0, Z[m[0]] > m[1]][:, None]
    h0 = max([a0[0]] + [hb.ajustar(g.B, y, S0, a0[1] + rng.normal(size=23) * .2, gtol=1e-3)[0] for _ in range(5)])
    h1 = max([m[3]] + [hb.ajustar(g.B, y, S, m[4] + rng.normal(size=24) * .2, gtol=1e-3)[0] for _ in range(5)])
    dif.append(2 * (h1 - h0) - 2 * (m[3] - a0[0]))
print("réplicas: cambio del LR al afinar, máx abs", np.abs(dif).max().round(4), np.round(dif, 3))
