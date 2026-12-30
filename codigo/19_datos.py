"""Paso 19: auditoría de datos.

  1. Curvas con fechas comunes de cotización: promedios mensuales usando solo los días
     en que están todas las tasas nominales y UF; se comparan con las curvas base
     (cero cupón y compensación a 2, 5 y 10 años, en puntos base).
  2. Diccionario de datos: código BDE, unidad, frecuencia, primera y última observación,
     días con dato y faltantes en la muestra.

Salidas: datos/curvas_fechas_comunes.csv, datos/diccionario_datos.csv
"""
import importlib.util

import numpy as np
import pandas as pd

from comun import DATOS, FIN, INICIO, leer_bcch, leer_ceros

spec = importlib.util.spec_from_file_location("cc", "02_curvas_cero.py")
cc = importlib.util.module_from_spec(spec); spec.loader.exec_module(cc)

CODIGOS = {
    "TPM": ("F022.TPM.TIN.D001.NO.Z.D", "Tasa de política monetaria", "% anual", "diaria"),
    "SPC_3M": ("F022.SPC.TPR.D090.NO.Z.D", "Swap promedio cámara nominal 90 días", "% anual, base 365", "diaria"),
    "SPC_6M": ("F022.SPC.TPR.D180.NO.Z.D", "Swap promedio cámara nominal 180 días", "% anual, base 365", "diaria"),
    "SPC_1Y": ("F022.SPC.TPR.D360.NO.Z.D", "Swap promedio cámara nominal 360 días", "% anual, base 365", "diaria"),
    **{f"SPC_{k}Y": (f"F022.SPC.TIN.AN{k:02d}.NO.Z.D", f"Swap promedio cámara nominal {k} años", "% anual, base 365", "diaria") for k in (2, 3, 4, 5, 10)},
    **{f"SPC_UF_{k}Y": (f"F022.SPC.TIN.AN{k:02d}.UF.Z.D", f"Swap promedio cámara UF {k} años", "% anual, base 365", "diaria") for k in (1, 2, 3, 4, 5, 10)},
    "BTP_10Y": ("F022.BTP.TIN.AN10.NO.Z.D", "Bono Tesorería en pesos 10 años (no usado)", "% anual", "diaria"),
    "IPC_VAR12": ("F074.IPC.V12.Z.EP23.C.M", "IPC, variación 12 meses, empalme 2023 (no usado)", "%", "mensual"),
    "IPC12_HIST": ("F074.IPC.IND.Z.EP09.C.M", "IPC, variación 12 meses, serie histórica", "%", "mensual"),
    "IMACEC": ("F032.IMC.IND.Z.Z.EP18.Z.Z.0.M", "Imacec, índice", "índice", "mensual"),
    "COBRE": ("F019.PPB.PRE.40.M", "Precio del cobre", "US$/lb", "mensual"),
    "EEE_11M": ("F089.IPC.V12.14.M", "EEE, inflación esperada a 11 meses", "%", "mensual"),
    "EEE_23M": ("F089.IPC.V12.15.M", "EEE, inflación esperada a 23 meses", "%", "mensual"),
}

if __name__ == "__main__":
    d = leer_bcch()
    # 1. fechas comunes
    cols = list(cc.NOM_COLS.values()) + list(cc.UF_COLS.values())
    dd = d[cols].loc[INICIO:FIN]
    comunes = dd.dropna()
    m_base = dd.resample("ME").mean()
    m_com = comunes.resample("ME").mean()
    z_base, z_com = cc.curvas_cero(m_base), cc.curvas_cero(m_com.reindex(m_base.index))
    filas = []
    for t in (2, 5, 10):
        nb, nc = z_base[f"nominal_{t:.1f}y"], z_com[f"nominal_{t:.1f}y"]
        ub, uc = z_base[f"uf_{t:.1f}y"], z_com[f"uf_{t:.1f}y"]
        for nombre, a, b in [("nominal", nb, nc), ("UF", ub, uc), ("compensación", nb - ub, nc - uc)]:
            dif = (b - a).dropna() * 100
            filas.append({"serie": nombre, "plazo": t, "dif_media_pb": dif.mean(), "dif_abs_media_pb": dif.abs().mean(),
                          "dif_max_abs_pb": dif.abs().max(), "meses": len(dif)})
    tab = pd.DataFrame(filas)
    tab.to_csv(DATOS / "curvas_fechas_comunes.csv", index=False)
    print(f"Días con todas las tasas: {len(comunes)} de {dd.notna().any(axis=1).sum()} días con alguna tasa")
    print(tab.round(2).to_string(index=False))
    # 2. diccionario
    dic = []
    for k, (cod, desc, unidad, frec) in CODIGOS.items():
        s = d[k].dropna() if k in d else pd.Series(dtype=float)
        muestra = d[k].loc[INICIO:FIN] if k in d else pd.Series(dtype=float)
        if frec == "diaria":
            obs = muestra.dropna()
            falt = np.nan
        else:
            mm = muestra.resample("ME").mean()
            obs, falt = mm.dropna(), int(mm.isna().sum())
        dic.append({"serie": k, "codigo_bde": cod, "descripcion": desc, "unidad": unidad, "frecuencia": frec,
                    "primera_obs": f"{s.index.min():%Y-%m-%d}" if len(s) else None,
                    "ultima_obs": f"{s.index.max():%Y-%m-%d}" if len(s) else None,
                    "obs_en_muestra": len(obs), "meses_faltantes_en_muestra": falt})
    for k, desc in [("VIXCLS", "VIX (CBOE, vía FRED), promedio mensual"), ("FEDFUNDS", "Tasa efectiva de fondos federales (FRED)")]:
        f = pd.read_csv(DATOS / f"fred_{k}.csv")
        dic.append({"serie": k, "codigo_bde": f"FRED:{k}", "descripcion": desc, "unidad": "índice" if k == "VIXCLS" else "%",
                    "frecuencia": "diaria" if k == "VIXCLS" else "mensual", "primera_obs": str(f.iloc[0, 0]), "ultima_obs": str(f.iloc[-1, 0])})
    pd.DataFrame(dic).to_csv(DATOS / "diccionario_datos.csv", index=False)
    print(pd.DataFrame(dic)[["serie", "primera_obs", "ultima_obs", "obs_en_muestra", "meses_faltantes_en_muestra"]].to_string(index=False))
