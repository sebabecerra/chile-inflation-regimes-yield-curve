"""Paso 23: validación con la Encuesta de Operadores Financieros (EOF).

Compara las expectativas del modelo ancla3 (estados filtrados, información hasta t) con las
medianas de la EOF: inflación en los meses 1 a 12 y 13 a 24 (modelo: inflación anual esperada
12 y 24 meses adelante) y TPM a 6, 12 y 24 meses. La EOF no se usa en la estimación.
Cada mes se promedian las encuestas de ese mes; los meses sin encuesta quedan vacíos.
El horizonte de 6 meses de la TPM pasó a ser "4 reuniones adelante" en febrero de 2018.

Entrada : datos/eof.csv (fecha y una columna por serie; lo descarga el notebook 01). También se puede
          armar con archivos bde_F089.EOF.*.csv: python 23_validacion_eof.py --crudos CARPETA
Salidas : datos/eof.csv, datos/validacion_eof.csv, datos/validacion_eof_series.csv,
          paper/figures/figA_eof.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import modelo as md
from comun import DATOS, FIGS, leer_bcch

SERIES = {"eof_pi_12": "F089.EOF.VII.12MS.D", "eof_pi_24": "F089.EOF.VII.S12M.D",
          "eof_tpm_6": "F089.EOF.TPM.6MS.D", "eof_tpm_12": "F089.EOF.TPM.12MS.D",
          "eof_tpm_24": "F089.EOF.TPM.24MS.D"}
CORTE = "2018-02-01"                       # cambio de frecuencia y de preguntas de la EOF


def armar_eof(carpeta):
    cols = {}
    for nombre, codigo in SERIES.items():
        d = pd.read_csv(Path(carpeta) / f"bde_{codigo}.csv")
        d.index = pd.to_datetime(d["indexDateString"], format="%d-%m-%Y")
        cols[nombre] = pd.to_numeric(d["value"], errors="coerce").dropna()
    pd.DataFrame(cols).rename_axis("fecha").to_csv(DATOS / "eof.csv")


def comparar(x, y):
    j = pd.concat([x, y], axis=1).dropna()
    d = j.iloc[:, 0] - j.iloc[:, 1]
    return {"meses": len(j), "desde": f"{j.index[0]:%Y-%m}", "hasta": f"{j.index[-1]:%Y-%m}",
            "corr": j.corr().iloc[0, 1], "media_modelo": j.iloc[:, 0].mean(), "media_encuesta": j.iloc[:, 1].mean(),
            "sd_encuesta": j.iloc[:, 1].std(), "sesgo": d.mean(), "rmse": np.sqrt((d ** 2).mean())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--crudos", help="carpeta con los archivos bde_F089.EOF.*.csv")
    args = ap.parse_args()
    if args.crudos:
        armar_eof(args.crudos)
    eof = pd.read_csv(DATOS / "eof.csv", parse_dates=["fecha"]).set_index("fecha")
    eof = eof.resample("ME").mean().reindex(md.IDX)

    mu, Phi, Om, H, Zm, c = md.desempacar(md.parametros_ancla3())
    _, (xf, _) = md.kalman(mu, Phi, Om, Om, H, Zm, c, md.Y_OBS, suavizar=True)

    def esperado(fila, h):
        """E_t de la observable (14 = inflación anual, 15 = TPM) h meses adelante."""
        Ph = np.linalg.matrix_power(Phi, h)
        return pd.Series(c[fila] + (mu + (xf - mu) @ Ph.T) @ Zm[fila], index=md.IDX)

    tpm = leer_bcch()["TPM"].resample("ME").mean().reindex(md.IDX)
    out, filas = eof.copy(), []
    casos = [("eof_pi_12", 14, 12), ("eof_pi_24", 14, 24), ("eof_tpm_6", 15, 6),
             ("eof_tpm_12", 15, 12), ("eof_tpm_24", 15, 24)]
    for col, fila, h in casos:
        out[col.replace("eof", "modelo")] = m = esperado(fila, h)
        for muestra, sel in [("total", slice(None)), ("hasta 2018-01", slice(None, "2018-01-31")),
                             ("desde 2018-02", slice(CORTE, None))]:
            filas.append({"serie": col, "muestra": muestra, **comparar(m.loc[sel], eof[col].loc[sel])})
        if fila == 15:                     # cambio esperado respecto de la TPM del mes
            filas.append({"serie": col, "muestra": "cambio esperado", **comparar(m - tpm, eof[col] - tpm)})
        else:                              # sensibilidad a la fecha: un mes menos de horizonte
            filas.append({"serie": col, "muestra": f"modelo a {h - 1} meses", **comparar(esperado(fila, h - 1), eof[col])})
    # tasa real corta esperada (TPM menos inflación), 12 y 24 meses
    for h in (12, 24):
        out[f"modelo_real_{h}"] = out[f"modelo_tpm_{h}"] - out[f"modelo_pi_{h}"]
        out[f"eof_real_{h}"] = eof[f"eof_tpm_{h}"] - eof[f"eof_pi_{h}"]
        filas.append({"serie": f"eof_real_{h}", "muestra": "total", **comparar(out[f"modelo_real_{h}"], out[f"eof_real_{h}"])})
    tab = pd.DataFrame(filas)
    tab.to_csv(DATOS / "validacion_eof.csv", index=False)
    out.rename_axis("date").to_csv(DATOS / "validacion_eof_series.csv")
    print(tab.round(2).to_string(index=False))

    fig, ax = plt.subplots(2, 2, figsize=(7.08, 4.4), sharex=True, layout="constrained")
    for a, (col, tit) in zip(ax.ravel(), [("pi_12", "a  Inflation, months 1 to 12"), ("pi_24", "b  Inflation, months 13 to 24"),
                                          ("tpm_12", "c  Policy rate, 12 months ahead"), ("tpm_24", "d  Policy rate, 24 months ahead")]):
        v = out.loc["2009-12-31":]
        a.plot(v.index, v[f"modelo_{col}"], color="#2166ac", lw=1.3, label="Model, anchored at 3%")
        e = v[f"eof_{col}"].dropna()
        a.plot(e.index, e, color="0.1", lw=1.1, ls="--", label="EOF survey (median)")
        a.set_title(tit, fontsize=9, loc="left"); a.set_ylabel("Percent", fontsize=8); a.tick_params(labelsize=8)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=8, frameon=False)
    fig.savefig(FIGS / "figA_eof.png", dpi=300); plt.close(fig)
