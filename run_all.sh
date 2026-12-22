#!/usr/bin/env bash
# Reproduce every synthetic-data result and the paper figures/tables (~6-8 minutes).
set -e
cd "$(dirname "$0")/src"
for s in stable bursty extreme masked; do python experiments.py calibrate $s; done
python experiments.py test
python experiments.py ablate
python experiments.py scale
python experiments.py spray
python experiments.py signif
python experiments.py memory
python make_report.py
echo "Done. Figures/tables are in paper/figs and paper/tables; CSVs in results/."
