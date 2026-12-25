"""Paso 6: regímenes con un umbral observable y escalera de covarianzas.

1. Estados suavizados del modelo ancla3 (covarianza constante) e innovaciones.
2. Búsqueda del candidato y umbral por BIC con el modelo de escala por bloque,
   admitiendo 'sin split' (modelo.buscar_umbral).
3. Escalera completa en el split elegido: (a) rápida, sobre innovaciones;
   (b) conjunta, reestimando todo el modelo de Kalman con --conjunta (~30-60 min).
4. Composición del riesgo de las tasas nominales a 2, 5 y 10 años por régimen.

Uso:
  python 06_regimenes.py              # búsqueda + escalera rápida
  python 06_regimenes.py --conjunta   # además reestima la escalera completa

Salidas: datos/candidatos.csv, datos/busqueda_umbral.csv, datos/regimenes_escalera.csv,
         datos/regimenes_shares.csv, datos/regimenes_seleccion.json,
         datos/kalman_regimen_<spec>_params.npy (con --conjunta)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import modelo as md
from comun import DATOS, candidatos

ap = argparse.ArgumentParser()
ap.add_argument("--conjunta", action="store_true")
args = ap.parse_args()
PLAZOS_SH = [2, 5, 10]
SPECS = ["constante", "escala", "bloque", "factor", "libre"]

# 1. estados suavizados del modelo base e innovaciones
p_base = md.parametros_ancla3()
mu, Phi, Om0, H, Z, c = md.desempacar(p_base)
ll_base, (xf, xsm) = md.kalman(mu, Phi, Om0, Om0, H, Z, c, md.Y_OBS, suavizar=True)
print(f"Modelo base ancla3 (sin split): log-verosimilitud {ll_base:.1f}")
E = md.innovaciones(xsm, mu, Phi)
Zc = candidatos(guardar=True).reindex(md.IDX).iloc[1:]      # alineado con las innovaciones
assert not Zc.isna().any().any(), Zc.isna().sum()

# 2. búsqueda
res = md.buscar_umbral(E, Zc, spec="bloque")
res["tabla"].to_csv(DATOS / "busqueda_umbral.csv", index=False)
mejores = res["tabla"].sort_values("bic").groupby("candidato").head(1).sort_values("bic")
print("Mejor umbral por candidato (BIC, escala por bloque):")
print(mejores.round(3).to_string(index=False))
print(f"Sin split: BIC {res['bic_sin_split']:.1f}  ->  "
      + (f"SPLIT: {res['candidato']} > {res['umbral']:.2f}" if res["split"] else "NO SE SELECCIONA SPLIT"))

# candidato a usar en la escalera: el elegido, o el mejor aunque pierda contra sin split
cand = res["candidato"] if res["split"] else mejores.iloc[0].candidato
umb = res["umbral"] if res["split"] else mejores.iloc[0].umbral
S_inn = (Zc[cand].values > umb).astype(int)
S_full = np.r_[0, S_inn]                                       # régimen del shock de cada mes
meses1 = Zc.index[S_inn == 1]

# 3a. escalera rápida (innovaciones)
n = len(E)
filas, sh = [], []
for spec in SPECS:
    ll, O0, O1 = md.ajustar_innov(E, None if spec == "constante" else S_inn, spec)
    k = md.NPAR[spec] + (0 if spec == "constante" else 1)
    filas.append({"metodo": "innovaciones", "spec": spec, "loglik": ll, "parametros": k,
                  "bic": -2 * ll + k * np.log(n)})
    for tau in PLAZOS_SH:
        v0, r0, p0 = md.composicion(O0, tau)
        v1, r1, p1 = md.composicion(O1, tau)
        sh.append({"metodo": "innovaciones", "spec": spec, "plazo": tau, "share_infl_R0": p0,
                   "share_infl_R1": p1, "delta_s_infl": p1 - p0, "var_R0_bp2": v0, "var_R1_bp2": v1})


# 3b. escalera conjunta (Kalman completo)
def negll_conjunta(x, spec):
    nb = len(p_base)
    try:
        mu_, Phi_, O0_, H_, Z_, c_ = md.desempacar(x[:nb])
        O1_ = md.omega1(O0_, spec, x[nb:])
    except np.linalg.LinAlgError:
        return 1e10
    return -md.kalman(mu_, Phi_, O0_, O1_, H_, Z_, c_, md.Y_OBS, S=S_full)


if args.conjunta:
    for spec in SPECS[1:]:
        ll_i, O0i, O1i = md.ajustar_innov(E, S_inn, spec)
        if spec == "escala":
            th0 = [np.log(np.trace(O1i) / np.trace(O0i))]
        elif spec in ("bloque", "factor"):
            d = np.sqrt(np.diag(O1i) / np.diag(O0i))
            th0 = np.log([d[:3].mean(), d[3:].mean()]) if spec == "bloque" else np.log(d)
        else:
            th0 = md.cov_a_chol(md.omega1(Om0, "bloque", np.log(
                [np.sqrt(np.diag(O1i)[:3] / np.diag(O0i)[:3]).mean(),
                 np.sqrt(np.diag(O1i)[3:] / np.diag(O0i)[3:]).mean()])))
        x0 = np.r_[p_base, th0]
        archivo = DATOS / f"kalman_regimen_{spec}_params.npy"
        t0 = time.time()
        r = minimize(negll_conjunta, x0, args=(spec,), method="L-BFGS-B",
                     options={"maxiter": 3000, "maxfun": 400000})
        np.save(archivo, r.x)
        print(f"  conjunta {spec}: loglik {-r.fun:.1f} ({r.nit} iter, {time.time() - t0:.0f} s)")

for spec in SPECS:
    if spec == "constante":
        ll, O0, O1 = ll_base, Om0, Om0
    else:
        archivo = DATOS / f"kalman_regimen_{spec}_params.npy"
        if not archivo.exists():
            continue
        x = np.load(archivo)
        mu_, Phi_, O0, H_, Z_, c_ = md.desempacar(x[:len(p_base)])
        O1 = md.omega1(O0, spec, x[len(p_base):])
        ll = md.kalman(mu_, Phi_, O0, O1, H_, Z_, c_, md.Y_OBS, S=S_full)
    k = len(p_base) + md.NREG[spec] + (0 if spec == "constante" else 1)
    filas.append({"metodo": "conjunta", "spec": spec, "loglik": ll, "parametros": k,
                  "bic": -2 * ll + k * np.log(md.T_OBS)})
    for tau in PLAZOS_SH:
        v0, r0, p0 = md.composicion(O0, tau)
        v1, r1, p1 = md.composicion(O1, tau)
        sh.append({"metodo": "conjunta", "spec": spec, "plazo": tau, "share_infl_R0": p0,
                   "share_infl_R1": p1, "delta_s_infl": p1 - p0, "var_R0_bp2": v0, "var_R1_bp2": v1})

esc = pd.DataFrame(filas)
esc.to_csv(DATOS / "regimenes_escalera.csv", index=False)
shares = pd.DataFrame(sh)
shares.to_csv(DATOS / "regimenes_shares.csv", index=False)
sel = {"split_seleccionado": res["split"], "candidato_usado": cand, "umbral": float(umb),
       "meses_regimen1": int(S_inn.sum()), "meses_total": int(n),
       "bic_sin_split": res["bic_sin_split"], "bic_mejor_split": res["bic_mejor"], "lr_sup": res["lr_sup"],
       "primer_mes_r1": f"{meses1.min():%Y-%m}" if len(meses1) else None}
(DATOS / "regimenes_seleccion.json").write_text(json.dumps(sel, indent=1))
print(json.dumps(sel, indent=1))
print("\nEscalera:"); print(esc.round(1).to_string(index=False))
print("\nComposición (participación de inflación):")
print(shares[shares.spec.isin(["constante", "bloque"])].round(3).to_string(index=False))
