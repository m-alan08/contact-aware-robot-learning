#!/bin/bash
# v2 main run + robustness variants, resumable (finished cells are skipped). Usage: run_predictability_v2.sh PYTHON
set -uo pipefail
PY=$1; C=results/predictability; O=$C/v2
$PY scripts/tactile_wam/predictability_v2.py --cache $C --out $O --tag main
$PY scripts/tactile_wam/predictability_v2.py --cache $C --out $O --tag res12x16 --res 12x16
$PY scripts/tactile_wam/predictability_v2.py --cache $C --out $O --tag alphawide --alphas 0.001,0.01,0.1,1,10,100,1000,10000,100000 --models ridge
date > $O/DONE
