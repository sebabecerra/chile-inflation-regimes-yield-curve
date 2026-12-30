"""Paso 16: ¿depende el régimen de un episodio? Umbrales interpretables.

Estimador rápido sobre las innovaciones de los factores suavizados (como 07 y 09).

  * de qué episodios vienen los meses del régimen elegido
  * búsqueda sin 2021–2023, sin 2008–2009 y sin ambos
  * entre episodios: umbral buscado solo hasta 2019 y aplicado a 2020–2026, y al revés;
    se mide si el split mejora el ajuste fuera de la muestra en que se buscó
  * umbrales fijos de IPC 3% (meta) y 4% (techo del rango de tolerancia), sin búsqueda

Salida: datos/episodios_umbrales.csv
"""
import json

import numpy as np
import pandas as pd

import modelo as md
from comun import DATOS, candidatos

mu, Phi, Om, H, Z, c = md.desempacar(md.parametros_ancla3())
_, (_, xsm) = md.kalman(mu, Phi, Om, Om, H, Z, c, md.Y_OBS, suavizar=True)
E_all = md.innovaciones(xsm, mu, Phi)
Zc_all = candidatos().reindex(md.IDX).iloc[1:]
fechas = Zc_all.index
sel = json.loads((DATOS / "regimenes_seleccion.json").read_text())
CAND, UMB = sel["candidato_usado"], sel["umbral"]

EP_GFC = (fechas >= "2008-01-01") & (fechas <= "2009-12-31")
EP_INF = (fechas >= "2021-01-01") & (fechas <= "2023-12-31")


def resumen(nombre, E, S, extra=None):
    """Ajuste con S dado: BIC contra sin split, razón de varianzas, Δs y LR de composición."""
    n = len(E)
    ll0 = md.ajustar_innov(E, None, "constante")[0]
    ll_e = md.ajustar_innov(E, S, "escala")[0]
    ll_b, O0, O1 = md.ajustar_innov(E, S, "bloque")
    fila = {"caso": nombre, "meses": n, "meses_r1": int(S.sum()),
            "dBIC_bloque_vs_sin_split": (-2 * ll_b + md.NPAR["bloque"] * np.log(n)) - (-2 * ll0 + md.NPAR["constante"] * np.log(n)),
            "lr_escala_vs_constante": 2 * (ll_e - ll0), "lr_comp": 2 * (ll_b - ll_e)}
    for t in (2, 5, 10):
        a, b = md.composicion(O0, t), md.composicion(O1, t)
        fila[f"razon_var_{t}a"] = b[0] / a[0]
        fila[f"ds_real_{t}a"] = b[1] - a[1]
    fila.update(extra or {})
    return fila


def buscado(nombre, mask):
    E, Zc = E_all[mask], Zc_all[mask]
    r = md.buscar_umbral(E, Zc.reset_index(drop=True), spec="bloque")
    m = r["tabla"].loc[r["tabla"].bic.idxmin()]
    S = (Zc[m.candidato].values > m.umbral).astype(int)
    return resumen(nombre, E, S, {"split": r["split"], "candidato": m.candidato, "umbral": m.umbral}), m


def fijo(nombre, mask, cand, umb):
    E, Zc = E_all[mask], Zc_all[mask]
    S = (Zc[cand].values > umb).astype(int)
    return resumen(nombre, E, S, {"split": None, "candidato": cand, "umbral": umb})


if __name__ == "__main__":
    todos = np.ones(len(E_all), bool)
    S_base = (Zc_all[CAND].values > UMB).astype(int)
    print(f"Meses del régimen ({CAND} > {UMB:.2f}): {S_base.sum()} — "
          f"2008-09: {S_base[EP_GFC].sum()}, 2021-23: {S_base[EP_INF].sum()}, "
          f"otros: {S_base[~EP_GFC & ~EP_INF].sum()}")
    filas = [fijo("base (umbral de 06)", todos, CAND, UMB)]
    for nom, mask in [("sin 2021-2023", ~EP_INF), ("sin 2008-2009", ~EP_GFC), ("sin ambos episodios", ~EP_GFC & ~EP_INF)]:
        f, _ = buscado(f"búsqueda {nom}", mask)
        filas.append(f)
        filas.append(fijo(f"umbral de 06, {nom}", mask, CAND, UMB))
    # entre episodios: buscar en una parte, aplicar en la otra
    pre, post = fechas < "2020-01-01", fechas >= "2020-01-01"
    for nom_b, mb, nom_a, ma in [("2008-2019", pre, "2020-2026", post), ("2020-2026", post, "2008-2019", pre)]:
        f, m = buscado(f"búsqueda en {nom_b}", mb)
        filas.append(f)
        if m.candidato is not None:
            filas.append(fijo(f"umbral de {nom_b} aplicado a {nom_a}", ma, m.candidato, m.umbral))
    # umbrales fijos interpretables
    for u in (3.0, 4.0):
        filas.append(fijo(f"IPC > {u:.0f}% fijo", todos, "ipc12", u))
    tab = pd.DataFrame(filas)
    tab.to_csv(DATOS / "episodios_umbrales.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["caso", "meses", "meses_r1", "candidato", "umbral", "dBIC_bloque_vs_sin_split",
            "lr_comp", "razon_var_10a", "ds_real_2a", "ds_real_5a", "ds_real_10a"]
    print(tab[cols].round(3).to_string(index=False))
