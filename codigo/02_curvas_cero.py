"""Paso 2: de tasas swap promedio cámara (SPC, tasas par) a curvas cero cupón.

Entrada : datos/bcch_series.csv (del notebook 01)
Salida  : datos/zero_curves_monthly.csv  (porcentaje, composición continua)

Convención: la ficha del BCCh dice tasas base 365, cierre del día.
  * plazos <= 18 meses: un solo pago, interés simple (aquí base 360, 90d = 0,25 años;
    con base 365 las tasas cero cambian <= 0,4 pb hasta 6m, 0,5 pb en promedio absoluto
    a 1 año (máx 2,3 pb), < 0,1 pb desde 2 años y 0 en UF: ver 24_verificaciones.py)
  * frecuencia de pago: intereses cada seis meses y principal al vencimiento (Varela, 2007)
  * plazos  > 18 meses: pata fija semestral
  * tasas par entre plazos cotizados: interpolación lineal
  * UF a 6 meses no se cotiza: se usa la tasa a 1 año (interés simple)
Se trabaja con el promedio mensual de las cotizaciones diarias.
"""
import numpy as np
import pandas as pd

from comun import DATOS, PLAZOS, PLAZOS_UF, panel_mensual

GRILLA = np.arange(0.5, 10.01, 0.5)      # fechas de pago semestrales


def bootstrap(par):
    """par: dict {plazo_en_años: tasa par en %}. Devuelve tasas cero (%, continua) en GRILLA."""
    t_obs = np.array(sorted(par))
    r_obs = np.array([par[t] for t in t_obs]) / 100
    r = np.interp(GRILLA, t_obs, r_obs)            # tasa par en cada fecha semestral
    df = np.empty_like(GRILLA)
    for i, (t, c) in enumerate(zip(GRILLA, r)):
        if t <= 1.5:                                 # un solo pago, interés simple
            df[i] = 1 / (1 + c * t)
        else:                                        # cupón semestral c/2
            df[i] = (1 - c / 2 * df[:i].sum()) / (1 + c / 2)
    return -np.log(df) / GRILLA * 100


NOM_COLS = {0.25: "SPC_3M", 0.5: "SPC_6M", 1: "SPC_1Y", 2: "SPC_2Y", 3: "SPC_3Y",
            4: "SPC_4Y", 5: "SPC_5Y", 10: "SPC_10Y"}
UF_COLS = {1: "SPC_UF_1Y", 2: "SPC_UF_2Y", 3: "SPC_UF_3Y", 4: "SPC_UF_4Y",
           5: "SPC_UF_5Y", 10: "SPC_UF_10Y"}


def curvas_cero(m):
    """m: panel mensual con las columnas SPC (tasas par, %). Devuelve DataFrame de tasas cero."""
    filas = []
    for fecha, x in m.iterrows():
        if x[list(NOM_COLS.values()) + list(UF_COLS.values())].isna().any():
            continue
        fila = {"month": fecha}
        # nominal: 3m y 6m son un solo pago, se convierten directo; el resto por bootstrap
        for t in (0.25, 0.5):
            fila[f"nominal_{t}y"] = np.log(1 + x[NOM_COLS[t]] / 100 * t) / t * 100
        zn = bootstrap({t: x[c] for t, c in NOM_COLS.items() if t >= 0.5})
        for t in PLAZOS[2:]:
            fila[f"nominal_{float(t):.1f}y"] = zn[GRILLA == t][0]
        # UF: sin 6 meses -> se usa la tasa a 1 año para la fecha de 6 meses
        par_uf = {t: x[c] for t, c in UF_COLS.items()}
        par_uf[0.5] = par_uf[1]
        zu = bootstrap(par_uf)
        for t in PLAZOS_UF:
            fila[f"uf_{float(t):.1f}y"] = zu[GRILLA == t][0]
        filas.append(fila)
    return pd.DataFrame(filas).set_index("month")


if __name__ == "__main__":
    z = curvas_cero(panel_mensual())
    z.to_csv(DATOS / "zero_curves_monthly.csv")
    print(f"Curvas cero: {len(z)} meses, {z.index.min():%Y-%m} a {z.index.max():%Y-%m}")
    print("10 años nominal, último mes: %.2f%%; UF: %.2f%%" % (z["nominal_10.0y"].iloc[-1], z["uf_10.0y"].iloc[-1]))
