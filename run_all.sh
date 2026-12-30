#!/usr/bin/env bash
# Reproduces all results, tables, figures and Additional file 2.
# Usage: bash run_all.sh path/to/raw_data_folder
# Run from the repository root. Takes about 1-2 hours on a 2-core laptop.
set -euo pipefail
RAW="${1:?Give the path to the folder with the raw data files (see README)}"
mkdir -p out_primary out_all figs
# Primary outcome: country-specific reports
HIST_SRC=n_out_specific python src/prep.py "$RAW" out_primary
YCOL=y_next_specific    python src/models.py out_primary   # temporal, rolling-origin, leave-one-region-out, sensitivity
YCOL=y_next_specific    python src/explain.py out_primary  # SHAP and stability (primary outcome)
# Secondary outcome: all reports
HIST_SRC=n_out          python src/prep.py "$RAW" out_all
YCOL=y_next             python src/models.py out_all
# Comparisons, tables and figures
python src/compare.py out_primary out_all                   # paired AUROC differences, top-20% metrics
python src/table1.py out_primary                            # Table 1
python src/figures.py out_primary out_all figs              # Figs 1-5
python src/addfile2.py                                      # Additional file 2 (.xlsx)
echo "Done. Results are in out_primary/, out_all/ and figs/"
