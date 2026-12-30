# Explainable machine learning to predict country-level notification of infectious disease outbreaks

Author: Charles Kiwalabye, Department of Computing, Faculty of Science and Technology, Victoria University, Kampala, Uganda (ORCID [0009-0000-9478-3509](https://orcid.org/0009-0000-9478-3509)).

Analysis code for: Kiwalabye C. *Explainable machine learning to predict country-level notification of infectious disease outbreaks: a global analysis of WHO Disease Outbreak News, 1996–2025.* (submitted to BMC Medical Informatics and Decision Making).

## Data

The data are not included in this repository. Put the following files in one folder (for example `raw/`):

| File | Source |
|---|---|
| `outbreaks_10102026.csv`, `isocodes.csv` | Torres Munguía JA et al. Global dataset of pandemic- and epidemic-prone disease outbreaks, update of 10 October 2026: https://github.com/jatorresmunguia/disease_outbreak_news (folder `Last update`; MIT licence). Original release: [Sci Data 2022;9:683](https://doi.org/10.1038/s41597-022-01797-2), [Figshare](https://doi.org/10.6084/m9.figshare.17207183) |
| `WDICSV.csv`, `WDICountry.csv` | World Bank, World Development Indicators, bulk CSV download: https://databank.worldbank.org/source/world-development-indicators |
| `wgi2026.xlsx` | World Bank, Worldwide Governance Indicators 2026 update (rename the downloaded file `wgidataset_with_sourcedata-2026.xlsx`): https://www.worldbank.org/en/publication/worldwide-governance-indicators |

## How to run

Requires Python 3.11 or later.

```bash
pip install -r requirements.txt
bash run_all.sh raw
```

On Windows without bash, run the commands in `run_all.sh` one by one (set the environment variables `HIST_SRC` and `YCOL` as shown; `explain.py` must also be run with `YCOL=y_next_specific`).

All random seeds are fixed (seed 2026), so the results should match the paper. Small differences can occur with other package versions.

## Design

- Unit of analysis: country-year, 217 economies. Predictors measured in year *t* (1996–2024); outcome is at least one report in WHO Disease Outbreak News in year *t* + 1 (1997–2025). COVID-19 records are excluded.
- Primary outcome: country-specific report (records derived only from reports covering 10 or more countries are excluded). Secondary outcome: any report.
- Models: outbreak-history logistic regression (benchmark), L2-penalised logistic regression, random forest, XGBoost; tuned by 5-fold country-grouped cross-validation on average precision.
- Validation: temporal (develop on outcome years 1997–2017, test on 2018–2025), rolling-origin (2008–2025) and leave-one-region-out; country-cluster bootstrap confidence intervals.
- Explanation: TreeSHAP on XGBoost, with stability across country-bootstrap refits.

## Scripts (in run order)

| Script | What it does | Outputs |
|---|---|---|
| `src/prep.py` | Builds the country-year panel, outcomes and predictors | `panel.csv`, `prep_info.json` |
| `src/models.py` | Temporal, rolling-origin, leave-one-region-out and sensitivity analyses | `temporal.json`, `temporal_preds.csv`, `rolling.csv`, `leave_region_out.csv`, `sensitivity.json` |
| `src/explain.py` | SHAP analysis and stability | `shap.json`, `shap_test.npy`, `shap_X.csv` |
| `src/compare.py` | Paired AUROC differences and top-20% metrics | `diffs.json` |
| `src/table1.py` | Table 1 | `table1a.json`, `table1b.json` |
| `src/figures.py` | Figures 1–5 | `figs/*.png` |
| `src/addfile2.py` | Additional file 2 | `Additional_file_2_Supplementary_tables.xlsx` |

## Licence

Code: MIT licence (see `LICENSE`). The data remain under the licences of their original providers.
