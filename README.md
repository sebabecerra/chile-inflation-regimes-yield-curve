# Magnitude or Composition? Inflation Regimes and Interest Rate Risk in Chile

Replication code for Becerra and Marivil, "Magnitude or Composition? Inflation Regimes and Interest Rate Risk in Chile".

The paper estimates a joint nominal–UF dynamic Nelson–Siegel model of the Chilean swap curves (SPC), anchored at the 3% inflation target, and asks whether a high-inflation regime changes the size of long-rate risk or its split between real rates and inflation compensation. It adds selection-aware inference, a Kalman-likelihood bootstrap, GARCH in state space and recursive density forecasts.

## Structure

- `codigo/` — scripts, run in order from this folder (comments are in Spanish; `codigo/LEEME.txt` describes each step).
- `datos/` — downloaded inputs and saved estimation outputs, so later steps run without re-estimating.
- `paper/` — LaTeX source (`main.tex`, `references.bib`), figures and tables.

## Data

Daily Swap Promedio Cámara rates, CPI, the policy rate, IMACEC, copper prices and the EEE survey come from the Central Bank of Chile statistical database (BDE) through its REST API; VIX and the federal funds rate come from FRED. Sample: January 2008 to November 2026, monthly averages of daily closing quotes.

To download the Central Bank series again, create `codigo/.env` with your own BDE credentials (`BCCH_API_TOKEN=...`). This file is excluded from the repository and must never be committed. The downloaded series are already in `datos/`.

## Running

```
pip install -r requirements.txt
cd codigo
python 02_curvas_cero.py
python 03_nelson_siegel_dos_pasos.py
python 04_kalman_conjunto.py --modelo ancla3      # add --estimar to re-estimate (~15-20 min)
python 06_regimenes.py                            # --conjunta: full Kalman ladder (~1 h)
python 07_simulacion.py
python 08_bootstrap_conjunto.py                   # ~1-2 h
python 09_robustez.py
python 11_garch.py                                # --validar 100: simulation check (~1.5 h)
python 12_pronosticos.py                          # ~2.5 h
python 13_robustez_datos.py
python 14_extras.py
python 05_figuras.py
python 10_tablas.py
```

All scripts use relative paths and fixed seeds. Times are for a 4-core laptop.
