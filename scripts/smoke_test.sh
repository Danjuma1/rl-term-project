#!/usr/bin/env bash
# End-to-end smoke test (2 seeds, 3k steps, reduced grid). Writes to results_smoke/ and figures_smoke/.
set -e; cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
$PY -m pytest -q tests
$PY scripts/tune.py --smoke
$PY scripts/run_experiments.py --smoke
$PY scripts/analyze.py --smoke
echo "SMOKE TEST OK"
