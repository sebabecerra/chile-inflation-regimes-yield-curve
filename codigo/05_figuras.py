"""Paso 5: figuras del paper, rotuladas en inglés (se guardan en paper/figures/).

fig1_rates.png               tasas, compensación inflacionaria, IPC y TPM
fig2_size_vs_composition.png tamaño vs composición del riesgo a 10 años (móvil 36m)
fig3_expectations_check.png  inflación esperada: modelo Kalman vs encuesta EEE

Requiere haber corrido 02, 03 y 04 (04 con --modelo libre y --modelo ancla3).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from comun import DATOS, FIGS, leer_ceros, panel_mensual

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
EPISODIOS = [("2008-09", "2009-06"), ("2019-10", "2020-06"), ("2021-06", "2023-06")]


def formato_fechas(ax, idx):
    ax.set_xlim(idx.min(), idx.max())
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def sombrear(ax):
    for a, b in EPISODIOS:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="0.9", lw=0, zorder=0)


zN, zU = leer_ceros()
m = panel_mensual().reindex(zN.index)
idx = zN.index

# ---------------------------------------------------------------- figura 1
fig, ax = plt.subplots(2, 1, figsize=(7.08, 4.6), sharex=True, layout="constrained")
sombrear(ax[0])
ax[0].plot(idx, zN[10], color="0.1", lw=1.3, label="Nominal, 10 years")
ax[0].plot(idx, zU[10], color="#2166ac", lw=1.3, ls="--", label="Real (UF), 10 years")
ax[0].plot(idx, zN[10] - zU[10], color="#b2182b", lw=1.1, ls=":", label="Inflation compensation, 10 years")
ax[0].set_ylabel("Percent"); ax[0].set_title("a  Zero-coupon rates, 10 years")
ax[0].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
sombrear(ax[1])
ax[1].plot(idx, zN[2] - zU[2], color="#b2182b", lw=1.1, label="Inflation compensation, 2 years")
ax[1].plot(idx, m["IPC12_HIST"], color="0.1", lw=1.3, label="CPI inflation, 12-month")
ax[1].plot(idx, m["TPM"], color="0.5", lw=1.1, ls="--", label="Policy rate (TPM)")
ax[1].axhline(3, color="0.6", lw=0.7, ls=":")
ax[1].set_ylabel("Percent"); ax[1].set_title("b  Inflation and the policy rate")
ax[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
formato_fechas(ax[1], idx)
fig.savefig(FIGS / "fig1_rates.png"); plt.close(fig)

# ---------------------------------------------------------------- figura 2
rol = pd.read_csv(DATOS / "rolling_36m.csv", parse_dates=["date"]).set_index("date")
fig, ax = plt.subplots(2, 1, figsize=(7.08, 4.2), sharex=True, layout="constrained")
ax[0].plot(rol.index, rol.var_10y_bp2, color="0.1", lw=1.3)
ax[0].set_ylabel("bp²"); ax[0].set_title("a  Size: one-step variance of the 10-year nominal rate (36-month window)")
ax[1].plot(rol.index, rol.share_infl, color="#b2182b", lw=1.3)
ax[1].set_ylabel("Share"); ax[1].set_ylim(0, 1)
ax[1].set_title("b  Composition: inflation-compensation share")
formato_fechas(ax[1], idx)
fig.savefig(FIGS / "fig2_size_vs_composition.png"); plt.close(fig)

# ---------------------------------------------------------------- figura 3
esp = {mod: pd.read_csv(DATOS / f"kalman_{mod}_expectativas.csv", parse_dates=["date"]).set_index("date")
       for mod in ["libre", "ancla3"] if (DATOS / f"kalman_{mod}_expectativas.csv").exists()}
if esp and "eee_11m" in next(iter(esp.values())):
    fig, ax = plt.subplots(2, 1, figsize=(7.08, 4.4), sharex=True, layout="constrained")
    for a, h in zip(ax, [11, 23]):
        a.axhline(3, color="0.6", lw=0.7, ls=":")
        a.plot(idx, next(iter(esp.values()))[f"eee_{h}m"], color="0.1", lw=1.3, label="EEE survey")
        if "libre" in esp:
            a.plot(idx, esp["libre"][f"modelo_{h}m"], color="#b2182b", lw=1.1, ls="--", label="Model, unrestricted")
        if "ancla3" in esp:
            a.plot(idx, esp["ancla3"][f"modelo_{h}m"], color="#2166ac", lw=1.3, label="Model, anchored at 3%")
        a.set_ylabel("Percent"); a.set_title(f"Expected 12-month CPI inflation, {h} months ahead")
        a.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    formato_fechas(ax[1], idx)
    fig.savefig(FIGS / "fig3_expectations_check.png"); plt.close(fig)
# ---------------------------------------------------------------- figura 4 (requiere 06)
import json  # noqa: E402

archivo_sel = DATOS / "regimenes_seleccion.json"
if archivo_sel.exists():
    from comun import candidatos  # noqa: E402
    sel = json.loads(archivo_sel.read_text())
    z = candidatos(externos=sel["candidato_usado"] in ("vix", "fed_funds"))[sel["candidato_usado"]].reindex(idx)
    S = z > sel["umbral"]
    sh = pd.read_csv(DATOS / "regimenes_shares.csv")
    met = "conjunta" if ((sh.metodo == "conjunta") & (sh.spec == "bloque")).any() else "innovaciones"
    b = sh[(sh.metodo == met) & (sh.spec == "bloque")].set_index("plazo")
    nombre = {"ipc12": "CPI inflation, 12-month (lagged)", "tpm": "Policy rate (lagged)",
              "imacec_aa": "IMACEC growth (lagged)", "cobre_aa": "Copper price change (lagged)"}
    fig, ax = plt.subplots(1, 2, figsize=(7.08, 3.3), layout="constrained", width_ratios=[1.5, 1])
    for t0, t1 in zip(idx[S.values & ~S.shift(1, fill_value=False).values],
                      idx[S.values & ~S.shift(-1, fill_value=False).values]):
        ax[0].axvspan(t0 - pd.offsets.MonthEnd(1), t1, color="0.88", lw=0, zorder=0)
    ax[0].plot(idx, z, color="0.1", lw=1.2)
    ax[0].axhline(sel["umbral"], color="#b2182b", lw=0.9, ls="--")
    ax[0].text(idx[-1], sel["umbral"], f" {sel['umbral']:.1f}", color="#b2182b", va="center", fontsize=8)
    ax[0].set_ylabel("Percent"); ax[0].set_title(f"a  Threshold variable: {nombre[sel['candidato_usado']]}")
    formato_fechas(ax[0], idx)
    x, w = range(len(b)), 0.38
    for k, (reg, desp) in enumerate([("R0", -w / 2), ("R1", w / 2)]):
        v, s = b[f"var_{reg}_bp2"], b[f"share_infl_{reg}"]
        ax[1].bar([i + desp for i in x], v * (1 - s), w, color="#2166ac", alpha=0.55 if k == 0 else 1,
                  label="Real" if k == 1 else None)
        ax[1].bar([i + desp for i in x], v * s, w, bottom=v * (1 - s), color="#b2182b",
                  alpha=0.55 if k == 0 else 1, label="Inflation comp." if k == 1 else None)
        for i, (vv, ss) in enumerate(zip(v, s)):
            ax[1].text(i + desp, vv, f"{reg}\n{ss:.0%}", ha="center", va="bottom", fontsize=7)
    ax[1].set_xticks(list(x), [f"{t}y" for t in b.index])
    ax[1].set_ylabel("One-step variance (bp²)"); ax[1].set_title("b  Size and composition by regime")
    ax[1].margins(y=0.18)
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, fontsize=8)
    fig.savefig(FIGS / "fig4_regimes.png"); plt.close(fig)

# ---------------------------------------------------------------- descomposición (requiere 04 ancla3)
archivo_f = DATOS / "kalman_ancla3_factores.csv"
if archivo_f.exists():
    from comun import LAM_PI, LAM_R, cargas_ns  # noqa: E402
    Fk = pd.read_csv(archivo_f, parse_dates=["date"]).set_index("date")
    fig, ax = plt.subplots(2, 1, figsize=(7.08, 4.4), sharex=True, layout="constrained")
    for a, tau, letra in zip(ax, [10, 2], "ab"):
        real = Fk[["L_R", "S_R", "C_R"]].values @ cargas_ns(tau, LAM_R)[0]
        infl = Fk[["L_pi", "S_pi", "C_pi"]].values @ cargas_ns(tau, LAM_PI)[0]
        sombrear(a)
        a.plot(Fk.index, real + infl, color="0.1", lw=1.3, label="Fitted nominal yield")
        a.plot(Fk.index, real, color="#2166ac", lw=1.2, ls="--", label="Real block")
        a.plot(Fk.index, infl, color="#b2182b", lw=1.2, ls=":", label="Inflation-compensation block")
        a.plot(Fk.index, zN[tau], color="0.6", lw=0.8, alpha=0.8, label="Observed nominal zero yield")
        a.set_ylabel("Percent"); a.set_title(f"{letra}  {tau}-year nominal yield")
        a.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    formato_fechas(ax[1], idx)
    fig.savefig(FIGS / "fig2_decomposition.png"); plt.close(fig)

# ---------------------------------------------------------------- figura 5 (requiere 11)
archivo_h = DATOS / "garch_h.csv"
if archivo_h.exists():
    gh = pd.read_csv(archivo_h, parse_dates=["date"]).set_index("date")
    fig, ax = plt.subplots(figsize=(7.08, 3.2), layout="constrained")
    reg = gh["regimen"].astype(bool)
    for t0, t1 in zip(gh.index[reg.values & ~reg.shift(1, fill_value=False).values],
                      gh.index[reg.values & ~reg.shift(-1, fill_value=False).values]):
        ax.axvspan(t0 - pd.offsets.MonthEnd(1), t1, color="0.88", lw=0, zorder=0)
    ax.plot(gh.index, gh["garch_s_h_comun"], color="0.1", lw=1.3, label="Scalar GARCH")
    ax.plot(gh.index, gh["garch_b_h_R"], color="#2166ac", lw=1.1, ls="--", label="Block GARCH, real")
    ax.plot(gh.index, gh["garch_b_h_pi"], color="#b2182b", lw=1.1, ls=":", label="Block GARCH, inflation comp.")
    ax.axhline(1, color="0.6", lw=0.7)
    ax.set_ylabel("Variance multiplier $h_t$")
    ax.set_title("Filtered conditional variance multipliers; shaded: high-inflation regime (CPI > 4.7%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3, fontsize=8)
    formato_fechas(ax, gh.index)
    fig.savefig(FIGS / "fig5_garch_vs_regime.png"); plt.close(fig)

print("Figuras guardadas en", FIGS)
