# Magnitude or Composition? Inflation Regimes and Interest Rate Risk in Chile

Replication code for Becerra and Marivil, "Magnitude or Composition? Inflation Regimes and Interest Rate Risk in Chile".

The paper estimates a joint nominal–UF dynamic Nelson–Siegel model of the Chilean swap curves (SPC), anchored at the 3% inflation target, and asks whether a high-inflation regime changes the size of long-rate risk or its split between real rates and inflation compensation. It adds selection-aware inference, Kalman-likelihood bootstraps, GARCH in state space, a threshold search repeated within the GARCH model, recursive density forecasts and a comparison with two expectations surveys.

## Structure

- `codigo/`: scripts, run from this folder (comments are in Spanish; `codigo/LEEME.txt` describes each step).
- `datos/`: downloaded inputs and saved estimation outputs, so tables and figures can be rebuilt without re-estimating.
- `paper/`: an earlier draft (LaTeX source, figures and tables). It has not been updated to the current version of the paper; steps 05, 10 and 37 write the current figures and tables into this folder.

## Data

- **Central Bank of Chile.** Daily Swap Promedio Cámara rates, the policy rate, CPI, IMACEC, copper prices and the EEE and EOF surveys and the Bank's published inflation compensation. Source and owner: Banco Central de Chile, Base de Datos Estadísticos (BDE). The downloaded series are in `datos/bcch_series.csv`, `datos/eof.csv`, `datos/spc_uf_20y.csv` and `datos/compensacion_bcch.csv`; codes are in `datos/diccionario_datos.csv` and `codigo/01_descarga_bcch.ipynb`. The zero-coupon curves and all estimates are our own calculations.
- **FRED.** The effective federal funds rate is included. The VIX (series VIXCLS, copyright Cboe) is not included: `python 01b_descarga_fred.py` downloads it, with no key needed. Run it before any step from 06 on, except 05, 10, 22, 23 and 37. Step 06 then writes `datos/candidatos.csv`, which contains the monthly VIX and is not included either.

Sample: January 2008 to November 2026, monthly averages of daily closing quotes.

To download the Central Bank series again, create `codigo/.env` with your own BDE credentials (`BCCH_API_TOKEN=...`) and run the notebook. Never commit that file. A new download may include later revisions, so results can differ slightly.

## Running

```
pip install -r requirements.txt
cd codigo
```

**Fast (minutes): rebuild the tables and figures from the saved outputs.**

```
python 05_figuras.py
python 10_tablas.py
python 37_tablas_garch.py ../paper/tables ../datos/fin_de_mes_v7
```

Figures 4 and D.7 of the paper are written by steps 14 and 23.

**Full re-estimation (roughly 20 hours on a 4-core laptop).** Run in this order; each step reads what the previous ones saved.

```
python 01b_descarga_fred.py                # VIX and federal funds rate (needed from step 06 on)
python 02_curvas_cero.py                   # SPC par rates -> zero-coupon curves
python 03_nelson_siegel_dos_pasos.py       # two-step NS, decay parameters
python 04_kalman_conjunto.py --modelo libre --estimar    # joint model without the 3% anchor (~20 min)
python 04_kalman_conjunto.py --modelo ancla3 --estimar   # joint model used in the paper (~20 min)
python 06_regimenes.py --conjunta          # threshold search and covariance ladder (~1 h)
python 07_simulacion.py                    # selection-aware inference, size, power (~5 min)
python 08_bootstrap_conjunto.py            # Kalman bootstrap, block scale (~2 h)
python 09_robustez.py                      # robustness of the regime
python 11_garch.py --validar 100           # GARCH in state space (~1.5 h)
python 12_pronosticos.py                   # real-time density forecasts (~4 h)
python 13_robustez_datos.py                # end-of-month, par rates, pension withdrawals (~30 min)
python 14_extras.py                        # secondary decomposition, bias correction (~7 min)
python 15_garch_regimen.py                 # GARCH combined with the inflation regime (~2 min)
python 16_episodios.py                     # episodes and interpretable thresholds (seconds)
python 17_bootstrap_specs.py               # bootstrap for factor scale and free covariance (~3 h)
python 18_sensibilidad.py                  # NS decays, starting values, identification (~1 h)
python 19_datos.py                         # data dictionary and common-date curves (seconds)
python 20_bootstrap_garch_regimen.py       # bootstrap p-values for step 15 (~2.5 h)
python 21_bootstrap_factor.py              # bootstrap p-value, factor scale against common scale (hours)
python 22_comparaciones.py                 # direct forecast comparisons, conditioning of loadings (seconds)
python 23_validacion_eof.py                # model expectations against the EOF survey (seconds)
python 24_verificaciones.py                # data checks and other figures quoted in the text (seconds)
python 33_busqueda_garch.py --caso base    # threshold search within the GARCH, 999 replications (~10 min per case)
python 34_bloque_garch.py --corte 4.7      # composition test, null: GARCH with a common-scale regime
python 34_bloque_garch.py --corte 4.4
python 35_reestimacion_completa.py --reps 100  # full model re-estimated in each sample (~1 h)
python 36_control_optimo.py                # optimizer check from random starting points
python 05_figuras.py
python 10_tablas.py
python 37_tablas_garch.py ../paper/tables ../datos/fin_de_mes_v7
```

Step 33 is run once for each case: `base`, `fijas`, `min10`, `min15`, `min25`, `sin0809`, `sin2123`, `core`, `ipc_sobre_vix`, `vix_sobre_ipc`. For the end-of-month rows, copy `codigo/` and `datos/` into a new folder `fin_de_mes/`, replace `zero_curves_monthly.csv` and `kalman_ancla3_params.npy` with the files in `datos/fin_de_mes_v7/`, and run the cases `base`, `ipc_sobre_vix` and `vix_sobre_ipc` there. Steps 33 to 36 need a C compiler (`cc`) and numba.

The composition test of step 20 simulates from a GARCH without a regime; the paper uses step 34 instead, which simulates from the correct null. `datos/reestimacion_completa.csv` is the output of step 35.

With other package versions, a few entries of `table_shares.tex`, which step 10 re-estimates, can change in the last digit.

Steps 12, 17, 18, 21 and 33 to 35 save partial results in `datos/parciales/` and resume after an interruption.

Seeds are fixed in each script (07: 2027, 08: 4041, 11: 9000, 14: 1998, 17: 6061, 18: 1818, 20: 8081, 21: 7071, 33: 33000, 34: 34000). Default replications: 999 (07); 999 (33, 34); 499 (07 power, 08, 17, 21); 199 (20); 100 (35). Results were obtained with Python 3.10.12 and the package versions in `requirements.txt`; steps 33 to 37 with Python 3.13.

## License

The code in `codigo/` is released under the MIT License (see `LICENSE`). The license does not cover the paper in `paper/`, whose rights belong to the authors, or the source data in `datos/`, which belong to the institutions named above.
