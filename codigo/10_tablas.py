"""Paso 10: todas las tablas LaTeX de paper/tables/ (usa las salidas guardadas de los pasos 06 a 23).

table_ladder.tex     escalera de covarianzas (Kalman completo) y selección
table_shares.tex     participación de la compensación inflacionaria por régimen,
                     Δs con intervalo simultáneo (bootstrap de 08) y varianzas
table_power.tex      tamaño y potencia del procedimiento (07)
table_robust.tex     robustez del régimen y la composición (09)
table_shares_all.tex composición para todas las covarianzas (06, 08, 17)
table_shares4.tex    composición en cuatro componentes
table_oos.tex        pronósticos de densidad (12)
table_garch_regime.tex  GARCH combinado con el régimen (15, 20)
table_episodes.tex   episodios y umbrales fijos (16)
table_sensitivity.tex  sensibilidad a λ y a los valores iniciales (18)
table_data_audit.tex cobertura de las tasas swap (datos descargados)
table_eof.tex        expectativas del modelo y encuesta EOF (23)

La carpeta de salida se puede cambiar con la variable de entorno TABLAS.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import modelo as md
from comun import DATOS, FIN, PROY, candidatos, leer_bcch

TAB = Path(os.environ.get("TABLAS", PROY / "paper" / "tables"))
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
archivo_f = DATOS / "bootstrap_factor.json"            # de 21_bootstrap_factor.py
if archivo_f.exists():
    pval["factor"] = f"{json.loads(archivo_f.read_text())['p_factor_lr']:.3f}"
L = [r"\begin{tabular}{lrrrr}", r"\toprule",
     r"Specification & Log-lik. & Parameters & BIC & Bootstrap $p$ \\", r"\midrule"]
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
z = candidatos(externos=sel["candidato_usado"] in ("vix", "fed_funds")).reindex(md.IDX)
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
        "nulo_garch": "Scalar GARCH, no regime", "alternativa": "Fitted block scale",
        **{f"potencia_{p:+d}": rf"Reallocation $\Delta s_{{10}}$ = {p:+d} pp" for p in (5, 10, 20, -5, -10, -20)}}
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
           "garch_b": "Block GARCH", "regimen_escala": "Scale regime", "regimen_bloque": "Block-scale regime",
           "garch_regimen": "Scalar GARCH $\\times$ regime"}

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


# ---------------------------------------------------------------- GARCH con régimen (15, 20)
gr = pd.read_csv(DATOS / "garch_regimen_resultados.csv").set_index("modelo")
bj = DATOS / "bootstrap_garch_regimen.json"
bg = json.loads(bj.read_text()) if bj.exists() else {}
LL = gr.loglik
nombres = {"garch_s": "Scalar GARCH", "garch_escala": "GARCH $\\times$ regime, common scale",
           "garch_bloque": "GARCH $\\times$ regime, block scale", "suave_escala": "GARCH $\\times$ logistic transition, common scale",
           "suave_bloque": "GARCH $\\times$ logistic transition, block scale"}
L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
     r"Model & Log-lik. & Param. & BIC & $\alpha+\beta$ & Variance mult. R / $\pi$ & $\Delta s^{R}_{10}$ (pp) \\", r"\midrule"]
for m, lab in nombres.items():
    r = gr.loc[m]
    mult = "--" if m == "garch_s" else f"{r.mult_R:.2f} / {r.mult_pi:.2f}"
    L.append(f"{lab} & {r.loglik:,.1f} & {int(r.parametros_cov)} & {r.bic_relativo:,.1f} & {r.alfa + r.beta:.3f} & {mult} & {pp(r.ds_10)} \\\\")
L += [r"\midrule"]
def pstr(k):
    return f", bootstrap $p={bg[k]:.3f}$" if k in bg else ""
L.append(rf"\multicolumn{{7}}{{l}}{{LR common scale vs scalar GARCH: {2*(LL.garch_escala-LL.garch_s):.2f}{pstr('p_escala')}; "
         rf"block vs common scale: {2*(LL.garch_bloque-LL.garch_escala):.2f}{pstr('p_bloque')}}} \\")
L += [r"\bottomrule", r"\end{tabular}"]
guardar("table_garch_regime.tex", L)

# ---------------------------------------------------------------- episodios y umbrales (16)
ep = pd.read_csv(DATOS / "episodios_umbrales.csv")
trad = {"base (umbral de 06)": "Baseline (CPI $>$ 4.7\\%)",
        "búsqueda sin 2021-2023": "Search without 2021--2023", "umbral de 06, sin 2021-2023": "CPI $>$ 4.7\\%, without 2021--2023",
        "búsqueda sin 2008-2009": "Search without 2008--2009", "umbral de 06, sin 2008-2009": "CPI $>$ 4.7\\%, without 2008--2009",
        "búsqueda sin ambos episodios": "Search without both episodes", "umbral de 06, sin ambos episodios": "CPI $>$ 4.7\\%, without both episodes",
        "búsqueda en 2008-2019": "Search in 2008--2019", "umbral de 2008-2019 aplicado a 2020-2026": "\\quad applied to 2020--2026",
        "búsqueda en 2020-2026": "Search in 2020--2026", "umbral de 2020-2026 aplicado a 2008-2019": "\\quad applied to 2008--2019",
        "IPC > 3% fijo": "CPI $>$ 3\\% (target), fixed", "IPC > 4% fijo": "CPI $>$ 4\\% (top of band), fixed"}
NOMV = {"ipc12": "CPI", "vix": "VIX", "tpm": "Policy rate", "fed_funds": "Fed funds", "imacec_aa": "IMACEC", "cobre_aa": "Copper"}
L = [r"\begin{tabular}{lllrrrrr}", r"\toprule",
     r"Case & Variable & Threshold & Months R1/total & $\Delta$BIC & Var. ratio 10y & $\Delta s^{R}_{10}$ (pp) & LR comp. \\", r"\midrule"]
for _, r in ep.iterrows():
    L.append(f"{trad.get(r.caso, r.caso)} & {NOMV.get(r.candidato, r.candidato)} & {r.umbral:.1f} & {int(r.meses_r1)}/{int(r.meses)} & "
             f"{r.dBIC_bloque_vs_sin_split:.1f} & {r.razon_var_10a:.2f} & {pp(r.ds_real_10a)} & {r.lr_comp:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
guardar("table_episodes.tex", L)

# ---------------------------------------------------------------- composición para todas las covarianzas (06, 08, 17)
bs_file = DATOS / "bootstrap_specs.json"
if bs_file.exists():
    bsp = json.loads(bs_file.read_text())
    bb = json.loads((DATOS / "bootstrap_conjunto.json").read_text())
    L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Covariance model & $\Delta s_{2}$ & $\Delta s_{5}$ & $\Delta s_{10}$ & Simult.\ 95\% CI, 10y & 90\% TOST interval, 10y & Converged \\", r"\midrule"]
    L.append(r"Constant & 0.0 & 0.0 & 0.0 & -- & -- & -- \\")
    L.append(r"Common scale & 0.0 & 0.0 & 0.0 & -- & -- & -- \\")
    rb = DATOS / "bootstrap_conjunto_replicas.csv"
    rb = pd.read_csv(rb) if rb.exists() else pd.DataFrame()
    conv_b = f"{100 * rb.convergio.mean():.0f}\\%" if "convergio" in rb else "n.r."
    o = bb["observado"]; ic = bb["ic_simultaneo_95"]["10"]; t9 = bb["ic_marginal_90_10a"]
    L.append(f"Block scale & {pp(o['ds2'])} & {pp(o['ds5'])} & {pp(o['ds10'])} & [{pp(ic[0])}, {pp(ic[1])}] & [{pp(t9[0])}, {pp(t9[1])}] & {conv_b} \\\\")
    for sp, lab in (("factor", "Factor scale"), ("libre", "Unrestricted")):
        o = bsp[sp]["observado"]; ic = bsp[sp]["ic_simultaneo_95"]["10"]; t9 = bsp[sp]["tost_90_10a"]
        L.append(f"{lab} & {pp(o['ds2'])} & {pp(o['ds5'])} & {pp(o['ds10'])} & [{pp(ic[0])}, {pp(ic[1])}] & [{pp(t9[0])}, {pp(t9[1])}] & "
                 f"{100 * bsp[sp]['frac_convergio']:.0f}\\%{'' if o['convergio'] else '$^{a}$'} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    guardar("table_shares_all.tex", L)

# ---------------------------------------------------------------- sensibilidad (18)
archivo_s = DATOS / "sensibilidad.csv"
if archivo_s.exists():
    se = pd.read_csv(archivo_s)
    etq = {"base": "Baseline", "lam_R_0.8": r"$\delta_R$ 20\% lower", "lam_R_1.2": r"$\delta_R$ 20\% higher",
           "lam_pi_0.8": r"$\delta_\pi$ 20\% lower", "lam_pi_1.2": r"$\delta_\pi$ 20\% higher",
           **{f"inicio_{i}": f"Starting point {i}" for i in range(1, 6)},
           "media por régimen (umbral de 06)": "Regime-specific innovation means"}
    L = [r"\begin{tabular}{lrrlrrr}", r"\toprule",
         r"Case & Log-lik. & Iterations & Selected split & Var.\ ratio 10y & $\Delta s_{10}$ (pp) & LR composition \\", r"\midrule"]
    for _, r in se.iterrows():
        ll = "--" if pd.isna(r.loglik) else f"{r.loglik:,.1f}"
        it = "--" if pd.isna(r.iteraciones) else f"{int(r.iteraciones):,}{'' if str(r.convergio) == 'True' else '$^{a}$'}"
        L.append(f"{etq[r.caso]} & {ll} & {it} & {NOMBRE[r.candidato]} $>$ {r.umbral:.2f}{UNIDAD.get(r.candidato, '')} & "
                 f"{r.razon_var_10a:.2f} & {pp(-r.ds_real_10a)} & {r.lr_comp:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    guardar("table_sensitivity.tex", L)

# ---------------------------------------------------------------- cobertura de los datos (01)
swaps = leer_bcch().filter(like="SPC").loc[:FIN]
swaps["SPC_UF_20Y"] = pd.read_csv(DATOS / "spc_uf_20y.csv", parse_dates=["fecha"]).set_index("fecha")["SPC_UF_20Y"]
dias = swaps.dropna(how="all").index                    # días con alguna tasa swap
L = [r"\begin{tabular}{lccccccc}", r"\toprule",
     r"Tenor & Nominal start & Nominal days & UF start & UF days & Common days & Common months & Missing in span (\%) \\", r"\midrule"]
for plazo in ["3M", "6M", "1Y", "2Y", "3Y", "4Y", "5Y", "10Y", "20Y"]:
    n, u = (swaps[k].dropna() if k in swaps else pd.Series(dtype=float) for k in (f"SPC_{plazo}", f"SPC_UF_{plazo}"))
    fila = [plazo.lower()]
    for s in (n, u):
        fila += [f"{s.index[0]:%Y-%m-%d}", str(len(s))] if len(s) else ["--", "0"]
    com = n.index.intersection(u.index)
    if len(com):
        tramo = ((dias >= com[0]) & (dias <= com[-1])).sum()
        fila += [str(len(com)), str(com.to_period("M").nunique()), f"{100 * (1 - len(com) / tramo):.1f}"]
    else:
        fila += ["--"] * 3
    L.append(" & ".join(fila) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
guardar("table_data_audit.tex", L)

# ---------------------------------------------------------------- encuesta EOF (23)
ve = pd.read_csv(DATOS / "validacion_eof.csv")
ve = ve[ve.muestra == "total"].set_index("serie")
etq = {"eof_pi_12": "Inflation, months 1 to 12", "eof_pi_24": "Inflation, months 13 to 24",
       "eof_tpm_6": "Policy rate, 6 months ahead", "eof_tpm_12": "Policy rate, 12 months ahead",
       "eof_tpm_24": "Policy rate, 24 months ahead", "eof_real_12": "Real short rate, 12 months ahead",
       "eof_real_24": "Real short rate, 24 months ahead"}
L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
     r"Expectation & Corr. & Mean, model & Mean, survey & Difference & RMSE \\", r"\midrule"]
for k, lab in etq.items():
    r = ve.loc[k]
    dif = f"{r.sesgo:.2f}" if r.sesgo >= 0 else f"$-{-r.sesgo:.2f}$"
    L.append(f"{lab} & {r['corr']:.2f} & {r.media_modelo:.2f} & {r.media_encuesta:.2f} & {dif} & {r.rmse:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
guardar("table_eof.tex", L)
