"""Paso 9: robustez del régimen y de la composición (estimador rápido, sobre innovaciones).

  * muestra sin 2008–2009 (la crisis financiera global coincide con inflación alta)
  * dejar fuera un candidato a la vez
  * mínimo por régimen de 15% y 25% (en vez de 20%)
  * factor scale en vez de escala por bloque para la búsqueda

Salida: datos/robustez_regimenes.csv
"""
import numpy as np
import pandas as pd

import modelo as md
from comun import DATOS, candidatos

mu, Phi, Om, H, Z, c = md.desempacar(md.parametros_ancla3())
_, (_, xsm) = md.kalman(mu, Phi, Om, Om, H, Z, c, md.Y_OBS, suavizar=True)
E_all = md.innovaciones(xsm, mu, Phi)
Zc_all = candidatos().reindex(md.IDX).iloc[1:]


def caso(nombre, E, Zc, spec="bloque", minimo=0.20):
    r = md.buscar_umbral(E, Zc.reset_index(drop=True), spec=spec, minimo=minimo)
    tab = r["tabla"]
    m = tab.loc[tab.bic.idxmin()]
    S = (Zc[m.candidato].values > m.umbral).astype(int)
    ll_e = md.ajustar_innov(E, S, "escala")[0]
    ll_b, O0, O1 = md.ajustar_innov(E, S, "bloque")
    fila = {"caso": nombre, "meses": len(E), "split": r["split"], "candidato": m.candidato,
            "umbral": m.umbral, "meses_r1": int(S.sum()), "dBIC_vs_sin_split": m.bic - r["bic_sin_split"],
            "lr_comp": 2 * (ll_b - ll_e)}
    for t in (2, 5, 10):
        a, b = md.composicion(O0, t), md.composicion(O1, t)
        fila[f"razon_var_{t}a"] = b[0] / a[0]
        fila[f"ds{t}"] = b[2] - a[2]
    return fila


filas = [caso("base", E_all, Zc_all)]
desde2010 = Zc_all.index >= "2010-01-01"
filas.append(caso("sin 2008-2009", E_all[desde2010], Zc_all[desde2010]))
for cn in Zc_all.columns:
    filas.append(caso(f"sin candidato {cn}", E_all, Zc_all.drop(columns=cn)))
filas.append(caso("mínimo 15%", E_all, Zc_all, minimo=0.15))
filas.append(caso("mínimo 25%", E_all, Zc_all, minimo=0.25))
filas.append(caso("búsqueda con escala por factor", E_all, Zc_all, spec="factor"))

rob = pd.DataFrame(filas)
rob.to_csv(DATOS / "robustez_regimenes.csv", index=False)
pd.set_option("display.width", 250)
print(rob.round(3).to_string(index=False))
