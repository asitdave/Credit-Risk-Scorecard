#!/usr/bin/env bash
# Reproduce everything: download + verify data, then execute the notebooks in order (outputs saved in place).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
$PY -m src.download_data
for nb in notebooks/0*.ipynb; do
  echo "== $nb"
  $PY -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "$nb"
done
echo "done: reports/metrics.json, reports/figures/"
