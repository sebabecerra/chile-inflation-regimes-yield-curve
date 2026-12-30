"""Paso 37: tablas de los pasos 33 y 34 (table_search_garch, table_robust_garch, table_garch_regime).
Uso: python 37_tablas_garch.py CARPETA_TABLES [CARPETA_DATOS_FIN_DE_MES]"""
import json
import sys
from pathlib import Path

import pandas as pd

from comun import DATOS

OUT = Path(sys.argv[1]); FM = Path(sys.argv[2]) if len(sys.argv) > 2 else DATOS.parent / "fin_de_mes" / "datos"
NOM = {"ipc12": "CPI inflation", "vix": "VIX", "tpm": "Policy rate", "imacec_aa": "IMACEC growth", "cobre_aa": "Copper price change",
       "fed_funds": "Fed funds rate", "core": "CPI excl.\\ volatile items"}
U = {"ipc12": "\\%", "tpm": "\\%", "imacec_aa": "\\%", "cobre_aa": "\\%", "fed_funds": "\\%", "core": "\\%", "vix": ""}
lee = lambda c, d=DATOS: json.loads((d / f"busqueda_garch_{c}.json").read_text())
num = lambda x, n=1: f"{x:.{2 if abs(x - 5.25) < 1e-9 else n}f}".replace("-", "$-$")
pv = lambda p: f"{p:.3f}"

b = lee("base"); t = pd.read_csv(DATOS / "busqueda_garch_base.csv")
L = ["\\begin{tabular}{lrrrrrr}", "\\toprule", "Variable & Threshold & Months & Variance mult. & LR & Search-adjusted $p$ & Selected under $H_0$ \\\\", "\\midrule"]
for v, d in b["por_variable"].items():
    f = t[(t.variable == v)].sort_values("lr").iloc[-1]
    L.append(f"{NOM[v]} & {num(d['corte'])}{U[v]} & {round(f.fraccion * 226)} & {d['multiplicador']:.2f} & {d['lr']:.1f} & {pv(d['p_busqueda_completa'])} & {100 * b['frecuencia_seleccion_H0'].get(v, 0):.0f}\\% \\\\")
L += ["\\midrule", f"\\multicolumn{{7}}{{l}}{{Critical values of the largest LR under $H_0$: 95\\%: {b['critico95']:.1f}; 99\\%: {b['critico99']:.1f} ({b['replicas']} replications)}} \\\\", "\\bottomrule", "\\end{tabular}"]
(OUT / "table_search_garch.tex").write_text("\n".join(L) + "\n")

filas = [("Baseline", "base", DATOS), ("Observed histories of the other four candidates", "fijas", DATOS), ("Minimum regime size 10\\%", "min10", DATOS), ("Minimum regime size 15\\%", "min15", DATOS),
         ("Minimum regime size 25\\%", "min25", DATOS), ("Excluding 2008--2009", "sin0809", DATOS), ("Excluding 2021--2023", "sin2123", DATOS),
         ("CPI excl.\\ volatile items instead of CPI", "core", DATOS), ("End-of-month quotes", "base", FM)]
L = ["\\begin{tabular}{lllrrrrrrr}", "\\toprule", " & \\multicolumn{6}{c}{Search over all variables} & \\multicolumn{3}{c}{Best inflation threshold} \\\\", "\\cmidrule(lr){2-7}\\cmidrule(lr){8-10}",
     "Case & Selected & Threshold & Mult. & LR & 95\\% crit. & $p$ & Threshold & LR & $p$ \\\\", "\\midrule"]
for n, c, d in filas:
    if not (d / f"busqueda_garch_{c}.json").exists():
        print("falta", n); continue
    x = lee(c, d); i = x["por_variable"]["core" if c == "core" else "ipc12"]
    L.append(f"{n} & {NOM[x['elegida']]} & {num(x['corte'])}{U[x['elegida']]} & {x['multiplicador']:.2f} & {x['lr_sup']:.1f} & {x['critico95']:.1f} & {pv(x['p'])} & {num(i['corte'])}\\% & {i['lr']:.1f} & {pv(i['p_busqueda_completa'])} \\\\")
L += ["\\midrule", "\\multicolumn{10}{l}{\\textit{One indicator added to the other}} \\\\"]
for n, c, d in [("Inflation added to the VIX", "ipc_sobre_vix", DATOS), ("VIX added to inflation", "vix_sobre_ipc", DATOS),
                ("Inflation added to the VIX, end-of-month quotes", "ipc_sobre_vix", FM), ("VIX added to inflation, end-of-month quotes", "vix_sobre_ipc", FM)]:
    if not (d / f"busqueda_garch_{c}.json").exists():
        print("falta", n); continue
    x = lee(c, d); L.append(f"{n} & {NOM[x['elegida']]} & {num(x['corte'])}{U[x['elegida']]} & {x['multiplicador']:.2f} & {x['lr_sup']:.1f} & {x['critico95']:.1f} & {pv(x['p'])} & & & \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(OUT / "table_robust_garch.tex").write_text("\n".join(L) + "\n")

a = (OUT / "table_garch_regime.tex").read_text().split("\n"); q = json.loads((DATOS / "bloque_garch_ipc12_4.7.json").read_text())
i = next(k for k, x in enumerate(a) if "multicolumn{7}" in x)
a[i] = f"\\multicolumn{{7}}{{l}}{{Block vs common scale: LR {q['lr_bloque']:.2f}, bootstrap $p={q['p_bloque']:.2f}$ (samples from GARCH $\\times$ regime, common scale)}} \\\\"
(OUT / "table_garch_regime.tex").write_text("\n".join(a))
