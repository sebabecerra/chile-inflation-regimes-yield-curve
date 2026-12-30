"""Paso 24: verificaciones de los datos y cifras sueltas que cita el texto del paper.

A. Compensación inflacionaria (SPC nominal menos SPC UF, tasas par) contra la que publica el
   Banco Central, a 2, 5 y 10 años: promedios mensuales de la muestra.
B. Plazos de 90, 180 y 360 días con base 360 (la usada en 02) contra días efectivos/365: cambio
   en las tasas cero cupón, y búsqueda de umbral con la medición y la dinámica fijas en ancla3.
C. Tasa cero cupón a 10 años menos tasa par.
D. Multiplicadores del GARCH dentro y fuera del régimen, y varianzas de la escala por factor.
E. TPM de largo plazo del modelo y expectativas a dos años de 2022 en las encuestas.

Entrada : datos/compensacion_bcch.csv (lo descarga el notebook 01). También se puede armar con
          archivos bde_F022.SWSP.*.csv: python 24_verificaciones.py --crudos CARPETA
Salida  : datos/verificaciones.csv. Requiere 06, 11, 14, 17 y 23, y el VIX (01b). Tarda segundos.
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

import modelo as md
from comun import DATOS, candidatos, leer_bcch, leer_ceros, panel_mensual

spec = importlib.util.spec_from_file_location("cc", Path(__file__).with_name("02_curvas_cero.py"))
cc = importlib.util.module_from_spec(spec); spec.loader.exec_module(cc)
PLAZOS_COMP = {2: "F022.SWSP.TAS.AN02.Z.Z.D", 5: "F022.SWSP.TAS.AN05.Z.Z.D", 10: "F022.SWSP.TAS.AN10.Z.Z.D"}
filas = []


def anotar(parte, cifra, valor):
    filas.append({"parte": parte, "cifra": cifra, "valor": float(valor)})


def armar_compensacion(carpeta):
    cols = {}
    for t, codigo in PLAZOS_COMP.items():
        d = pd.read_csv(Path(carpeta) / f"bde_{codigo}.csv")
        d.index = pd.to_datetime(d["indexDateString"], format="%d-%m-%Y")
        cols[f"COMP_{t}Y"] = pd.to_numeric(d["value"], errors="coerce").dropna()
    pd.DataFrame(cols).rename_axis("fecha").to_csv(DATOS / "compensacion_bcch.csv")


def nominal_365(m):
    """Tasas cero nominales con los plazos cortos medidos en días efectivos/365."""
    out = {}
    for fecha, x in m.iterrows():
        fila = {t: np.log(1 + x[c] / 100 * dias / 365) / (dias / 365) * 100
                for t, c, dias in ((0.25, "SPC_3M", 90), (0.5, "SPC_6M", 180))}
        z = cc.bootstrap({180 / 365: x["SPC_6M"], 360 / 365: x["SPC_1Y"], **{t: x[f"SPC_{t}Y"] for t in (2, 3, 4, 5, 10)}})
        fila.update({t: z[cc.GRILLA == t][0] for t in (1, 2, 3, 4, 5, 10)})
        out[fecha] = fila
    return pd.DataFrame(out).T


def regimen(Y, Zc):
    """Búsqueda de umbral y composición a 10 años sobre las innovaciones suavizadas."""
    _, (_, xs) = md.kalman(mu, Phi, Om, Om, H, Zm, c, Y, suavizar=True)
    E = md.innovaciones(xs, mu, Phi)
    tab = md.buscar_umbral(E, Zc.reset_index(drop=True), spec="bloque")["tabla"]
    k = tab.loc[tab.bic.idxmin()]
    S = (Zc[k.candidato].values > k.umbral).astype(int)
    _, O0, O1 = md.ajustar_innov(E, S, "bloque")
    a, b = md.composicion(O0, 10), md.composicion(O1, 10)
    return k.candidato, k.umbral, S.sum(), b[0] / a[0], 100 * (b[2] - a[2])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--crudos", help="carpeta con los archivos bde_F022.SWSP.*.csv")
    args = ap.parse_args()
    if args.crudos:
        armar_compensacion(args.crudos)
    m = panel_mensual()

    # A. compensación publicada
    pub = pd.read_csv(DATOS / "compensacion_bcch.csv", parse_dates=["fecha"]).set_index("fecha").resample("ME").mean()
    for t in PLAZOS_COMP:
        j = pd.concat([m[f"SPC_{t}Y"] - m[f"SPC_UF_{t}Y"], pub[f"COMP_{t}Y"]], axis=1).dropna()
        d = 100 * (j.iloc[:, 0] - j.iloc[:, 1]).loc[m.index[0]:]
        anotar("A", f"correlación {t} años", j.loc[m.index[0]:].corr().iloc[0, 1])
        anotar("A", f"diferencia absoluta media {t} años (pb)", d.abs().mean())

    # B. base 360 contra días efectivos/365
    mu, Phi, Om, H, Zm, c = md.desempacar(md.parametros_ancla3())
    zN, zU = leer_ceros()
    z365 = nominal_365(m).reindex(md.IDX)
    for t in z365:
        d = 100 * (z365[t] - zN[t]).abs()
        anotar("B", f"cambio absoluto medio {t} años (pb)", d.mean())
        anotar("B", f"cambio absoluto máximo {t} años (pb)", d.max())
    Zc = candidatos().reindex(md.IDX).iloc[1:]
    Y365 = md.Y_OBS.copy()
    Y365[:, len(md.TU):len(md.TU) + len(md.TN)] = z365[md.TN].values
    for nombre, Y in (("base 360", md.Y_OBS), ("base 365", Y365)):
        var, umbral, meses, razon, ds = regimen(Y, Zc)
        print(f"B. {nombre}: {var} > {umbral:.2f}, {meses} meses, razón de varianzas {razon:.2f}, Δs10 {ds:+.2f} pp")
        for k, v in (("umbral", umbral), ("meses en régimen alto", meses), ("razón de varianzas 10 años", razon),
                     ("cambio de participación 10 años (pp)", ds)):
            anotar("B", f"{nombre}: {k}", v)

    # C. cero cupón menos par
    for nombre, cero, par in (("nominal", zN[10], m["SPC_10Y"]), ("UF", zU[10], m["SPC_UF_10Y"])):
        d = 100 * (cero - par)
        for k, v in (("media", d.mean()), ("mínimo", d.min()), ("máximo", d.max())):
            anotar("C", f"{nombre} 10 años, {k} (pb)", v)

    # D. GARCH y escala por factor
    g = pd.read_csv(DATOS / "garch_h.csv", parse_dates=["date"]).set_index("date")
    S = g["regimen"] > 0
    anotar("D", "GARCH escalar, media fuera del régimen", g["garch_s_h_comun"][~S].mean())
    anotar("D", "GARCH escalar, media dentro del régimen", g["garch_s_h_comun"][S].mean())
    anotar("D", "GARCH por bloques, correlación", g["garch_b_h_R"].corr(g["garch_b_h_pi"]))
    anotar("D", "GARCH por bloques, máximo real", g["garch_b_h_R"].max())
    anotar("D", "GARCH por bloques, máximo inflación", g["garch_b_h_pi"].max())
    mult = np.exp(2 * np.load(DATOS / "bootstrap_specs_theta_factor.npy")[-6:])
    anotar("D", "escala por factor, varianza del nivel real", mult[0])
    anotar("D", "escala por factor, varianza del nivel de inflación", mult[3])

    # E. expectativas
    v = pd.read_csv(DATOS / "validacion_eof_series.csv", parse_dates=["date"]).set_index("date")
    eee = pd.read_csv(DATOS / "kalman_ancla3_expectativas.csv", parse_dates=["date"]).set_index("date")
    rc = pd.read_csv(DATOS / "descomposicion_secundaria.csv", parse_dates=["date"]).set_index("date")["RC_10a"]
    brecha = (v["modelo_real_24"] - v["eof_real_24"]).mean()
    anotar("E", "TPM de largo plazo del modelo", c[15] + Zm[15] @ mu)
    anotar("E", "TPM promedio de la muestra", leer_bcch()["TPM"].resample("ME").mean().reindex(md.IDX).mean())
    anotar("E", "EOF, inflación meses 13 a 24, promedio 2022", v.loc["2022", "eof_pi_24"].mean())
    anotar("E", "modelo, inflación a 24 meses, promedio 2022", v.loc["2022", "modelo_pi_24"].mean())
    anotar("E", "EEE a 23 meses, máximo 2022", eee.loc["2022", "eee_23m"].max())
    anotar("E", "EEE a 23 meses, correlación con el modelo", eee["modelo_23m"].corr(eee["eee_23m"]))
    anotar("E", "brecha de tasa real a 24 meses (modelo menos EOF)", brecha)
    anotar("E", "RC(10) medio", rc.mean())
    anotar("E", "RC(10) medio si la brecha se mantuviera", rc.mean() + brecha)

    tab = pd.DataFrame(filas)
    tab.to_csv(DATOS / "verificaciones.csv", index=False)
    print(tab.round(4).to_string(index=False))
