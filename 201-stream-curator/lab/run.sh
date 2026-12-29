#!/usr/bin/env bash
set -euo pipefail
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m lab.train "$@"
python -m lab.export >run/parity.json
python -m lab.evaluate >run/quality.json
python -m lab.report >run/guard.json
python -m lab.tabular >run/tabular.json
python -m lab.dashboard
python -m lab.feedback >run/feedback.json
python -m unittest -v test_curator lab.check_pipeline
cat run/{parity,quality,guard,feedback}.json
