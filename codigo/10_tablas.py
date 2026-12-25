"""Paso 10: tablas LaTeX del Hito 2 para paper/tables/ (requiere 06 --conjunta, 07, 08 y 09).

table_ladder.tex     escalera de covarianzas (Kalman completo) y selección
table_shares.tex     participación de la compensación inflacionaria por régimen,
                     Δs con intervalo simultáneo (bootstrap de 08) y varianzas
table_power.tex      tamaño y potencia del procedimiento (07)
table_robust.tex     robustez del régimen y la composición (09)
"""
import json

import numpy as np
import pandas as pd

import modelo as md
from comun import DATOS, PROY

TAB = PROY / "paper" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
sel = json.loads((DATOS / "regimenes_seleccion.json").read_text())
inf = json.loads((DATOS / "inferencia_regimenes.json").read_text())
bs = json.loads((DATOS / "bootstrap_conjunto.json").read_text())
VEREDICTO = {"composición estable": "stable composition", "reasignación": "reallocation",
             "inconcluso": "inconclusive"}
UNIDAD = {"ipc12": r"\%", "tpm": r"\%", "fed_funds": r"\%"}
NOMBRE = {"ipc12": "CPI inflation", "tpm": "Policy rate", "imacec_aa": "IMACEC growth",
          "cobre_aa": "Copper price change", "vix": "VIX", "fed_funds": "Fed funds rate"}


def guardar(nombre, lineas):
    (TAB / nombre).write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print("escrita", TAB / nombre)


def pp(x, d=1):
    return f"{100 * x:+.{d}f}"


# ---------------------------------------------------------------- escalera
esc = pd.read_csv(DATOS / "regimenes_escalera.csv")
esc = esc[esc.metodo == "conjunta"].set_index("spec")
etiqueta = {"constante": "Constant (no split)", "escala": "Scale", "bloque": "Block scale",
            "factor": "Factor scale", "libre": "Unrestricted"}
pval = {"constante": f"{inf['p_split_ajustado']:.3f}", "bloque": f"{bs['p_composicion_lr']:.3f}"}
L = [r"\begin{tabular}{lrrrr}", r"\toprule",
     r"Specification & Log-lik. & Parameters & BIC & Selection-aware $p$ \\", r"\midrule"]
for s in ["constante", "escala", "bloque", "factor", "libre"]:
    r = esc.loc[s]
    L.append(f"{etiqueta[s]} & {r.loglik:,.1f} & {int(r.parametros)} & {r.bic:,.1f} & {pval.get(s, '--')} \\\\")
archivo_g = DATOS / "garch_resultados.csv"
if archivo_g.exists():
    g = pd.read_csv(archivo_g).set_index("modelo")
    etq = {"const": "Constant", "escala": "Scale regime", "bloque": "Block-scale regime",
           "garch_s": "Scalar GARCH", "garch_b": "Block GARCH"}
    L += [r"\midrule", r"\multicolumn{5}{l}{\textit{Covariance only (measurement and dynamics fixed at the baseline)}}\\"]
    for m in ["const", "escala", "bloque", "garch_s", "garch_b"]:
        r = g.loc[m]
        L.append(f"{etq[m]} & {r.loglik:,.1f} & {int(r.parametros_cov)} & {r.bic_relativo:,.1f} & -- \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
guardar("table_ladder.tex", L)

# ---------------------------------------------------------------- composición
z = pd.read_csv(DATOS / "candidatos.csv", parse_dates=["month"]).set_index("month").reindex(md.IDX)
S = np.r_[0, (z[sel["candidato_usado"]].values[1:] > sel["umbral"]).astype(int)]
mu, Phi, Om, H, Z, c = md.desempacar(md.parametros_ancla3())
# misma estimación que 08 (covarianzas por MV de Kalman, medición fija)
from scipy.optimize import minimize  # noqa: E402


def negll(th):
    O0 = md.chol_a_cov(th[:md.NCOV0])
    return -md.kalman(mu, Phi, O0, md.omega1(O0, "bloque", th[md.NCOV0:]), H, Z, c, md.Y_OBS, S=S)


th = minimize(negll, np.r_[md.cov_a_chol(Om), np.log(2.0), np.log(2.0)], method="L-BFGS-B").x
O0 = md.chol_a_cov(th[:md.NCOV0]); O1 = md.omega1(O0, "bloque", th[md.NCOV0:])
L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
     r"Maturity & Share R0 & Share R1 & $\Delta s$ (pp) & Simult.\ 95\% CI (pp) & $v$ R0 / R1 (bp$^2$) \\", r"\midrule"]
for t in [2, 5, 10]:
    a, b = md.composicion(O0, t), md.composicion(O1, t)
    lo, hi = bs["ic_simultaneo_95"][str(t)]
    L.append(f"{t} years & {a[2]:.3f} & {b[2]:.3f} & {pp(b[2] - a[2])} & [{pp(lo)}, {pp(hi)}] & "
             f"{a[0]:,.0f} / {b[0]:,.0f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
guardar("table_shares.tex", L)

# ---------------------------------------------------------------- composición en cuatro componentes
# Cargas lineales de EI, ER sobre el estado (modelo ancla3): ver 14_extras.py y el apéndice.
g_pi, g_i = Z[14], Z[15]
L4 = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
      r" & \multicolumn{4}{c}{Regime 0} & \multicolumn{4}{c}{Regime 1} \\",
      r"Maturity & $ER$ & $RC$ & $EI$ & $IC$ & $ER$ & $RC$ & $EI$ & $IC$ \\", r"\midrule"]
for t in [2, 5, 10]:
    b, bR, bP = md.cargas_nominal(t)
    Ph = [np.linalg.matrix_power(Phi, h) for h in range(1, 12 * t + 1)]
    w_EI = np.mean([Ph[12 * k - 1].T @ g_pi for k in range(1, t + 1)], 0)
    w_ER = np.mean([P_.T @ (g_i - g_pi) for P_ in Ph], 0)
    comps = [w_ER, bR - w_ER, w_EI, bP - w_EI]
    fila = [f"{t} years"]
    for O in (O0, O1):
        v = b @ O @ b
        fila += [f"{w @ O @ b / v:.2f}" for w in comps]
    L4.append(" & ".join(fila) + r" \\")
L4 += [r"\bottomrule", r"\end{tabular}"]
guardar("table_shares4.tex", L4)

# ---------------------------------------------------------------- potencia
pot = pd.read_csv(DATOS / "potencia.csv").set_index("dgp")
fila = {"nulo_sin_split": "No split, constant covariance", "nulo_escala": "Scale only",
        "alternativa": "Fitted block scale", "potencia_5": r"Reallocation $\Delta s_{10}$ = +5 pp",
        "potencia_10": r"Reallocation $\Delta s_{10}$ = +10 pp", "potencia_20": r"Reallocation $\Delta s_{10}$ = +20 pp"}
L = [r"\begin{tabular}{lrrr}", r"\toprule",
     r"Data-generating process & Split selected & Correct variable & Composition test rejects (5\%) \\", r"\midrule"]
for k, lab in fila.items():
    r = pot.loc[k]
    L.append(f"{lab} & {r.frac_split:.3f} & {r.frac_candidato_elegido:.3f} & {r.rechazo_composicion_5pct:.3f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
guardar("table_power.tex", L)

# ---------------------------------------------------------------- pronósticos (requiere 12)
archivo_p = DATOS / "pronosticos_resumen.csv"
if archivo_p.exists():
    pr = pd.read_csv(archivo_p)
    etq = {"const": "Constant covariance", "ewma": "EWMA ($\\lambda=0.97$)", "garch_s": "Scalar GARCH",
           "garch_b": "Block GARCH", "regimen_escala": "Scale regime", "regimen_bloque": "Block-scale regime"}

    def celda(r, k):
        if pd.isna(r.get(f"{k}_dif_vs_const")):
            return f"{r[k]:.2f}"
        return f"{r[f'{k}_dif_vs_const']:+.2f} ({r[f'{k}_p']:.2f})"
    L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{Log score, 16 series} & \multicolumn{2}{c}{Log score, 10y yields} & QLIKE & 90\% cov. \\",
         r"Model & 2016--26 & 2021--26 & 2016--26 & 2021--26 & 10y nom. & 10y nom. / UF \\", r"\midrule"]
    a, b = pr[pr.periodo == "2016-2026"].set_index("modelo"), pr[pr.periodo == "2021-2026"].set_index("modelo")
    for m in etq:
        ra, rb = a.loc[m], b.loc[m]
        L.append(f"{etq[m]} & {celda(ra, 'logscore_16')} & {celda(rb, 'logscore_16')} & {celda(ra, 'logscore_10a')} & "
                 f"{celda(rb, 'logscore_10a')} & {ra.qlike_n10:.2f} & {ra.cobertura90_n10:.2f} / {ra.cobertura90_uf10:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    guardar("table_oos.tex", L)

# ---------------------------------------------------------------- robustez
rob = pd.read_csv(DATOS / "robustez_regimenes.csv")
L = [r"\begin{tabular}{lllrrr}", r"\toprule",
     r"Check & Selected split & Months R1 & Var.\ ratio 10y & $\Delta s_{10}$ (pp) & LR composition \\", r"\midrule"]
def caso_en(s):
    s = s.replace("base", "Baseline").replace("sin 2008-2009", "Excluding 2008--2009")
    s = s.replace("mínimo", "Minimum regime size").replace("búsqueda con escala por factor", "Search with factor scale")
    for k, v in NOMBRE.items():
        s = s.replace(f"sin candidato {k}", f"Without {v}")
    return s.replace("%", r"\%")


for _, r in rob.iterrows():
    split = f"{NOMBRE[r.candidato]} $>$ {r.umbral:.2f}{UNIDAD.get(r.candidato, '')}" if r.split else "no split"
    L.append(f"{caso_en(r.caso)} &{split} & {int(r.meses_r1)} & {r.razon_var_10a:.2f} & {pp(r.ds10)} & {r.lr_comp:.2f} \\\\")
archivo_m = DATOS / "robustez_modelo.csv"
if archivo_m.exists():
    rm = pd.read_csv(archivo_m)
    nombres_m = {"IPC rezagado 2 meses": "CPI lagged two months", "interceptos libres (AFNS)":
                 "Free measurement intercepts (nests AFNS adjustment)"}
    for _, r in rm[rm.caso.isin(nombres_m)].iterrows():
        split = f"{NOMBRE[r.candidato]} $>$ {r.umbral:.2f}{UNIDAD.get(r.candidato, '')}"
        L.append(f"{nombres_m[r.caso]} & {split} & {int(r.meses_r1)} & {r.razon_var_10a:.2f} & {pp(r.ds10)} & {r.lr_comp:.2f} \\\\")
archivo_d = DATOS / "robustez_datos.csv"
if archivo_d.exists():
    rd = pd.read_csv(archivo_d)
    nombres_d = {"base": "Baseline", "fin_de_mes": "End-of-month quotes", "tasas_par": "Par swap rates",
                 "sin_retiros": "Excluding pension withdrawals (Jul 2020--Jun 2021)"}
    L += [r"\midrule", r"\multicolumn{6}{l}{\textit{Full re-estimation; share differences and LR from the Kalman covariance estimator}}\\"]
    for _, r in rd.iterrows():
        split = f"{NOMBRE[r.candidato]} $>$ {r.umbral:.2f}{UNIDAD.get(r.candidato, '')}" if r.split else "no split"
        L.append(f"{nombres_d[r.caso]} & {split} & {int(r.meses_r1)} & {r.razon_var_10a:.2f} & {pp(r.ds10)} & {r.lr_comp_kalman:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
guardar("table_robust.tex", L)
