#!/bin/sh
# The scores of whole windows (version 0.6.0) on the small benchmarks (REPORT.md section 7.17):
# four runs of the default version (default patch and two tokens a window, trained and untrained), 5 seeds, and
# the reference scores (no network; PyOD's TimeSeriesOD with KNN and AutoEncoder). All five at a time, two threads
# each. Finished runs (a log ending in "ALL DONE") are skipped.
#   sh benchmarks/run_ts_window.sh
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-.venv/bin/python}
OUT=results/ts_window
mkdir -p "$OUT"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
one() {   # name, options
    name=$1; shift
    if tail -n 1 "$OUT/$name.log" 2>/dev/null | grep -q 'ALL DONE'; then return; fi
    $PY benchmarks/bench_ts_jepa_final.py --seeds 5 --threads 2 --modes block --window-scores "$@" \
        --out "$OUT/$name.csv" > "$OUT/$name.log" 2>&1
}
one default_trained &
one default_untrained --epochs 0 &
one tokens2_trained --tokens 2 &
one tokens2_untrained --tokens 2 --epochs 0 &
if ! tail -n 1 "$OUT/ref.log" 2>/dev/null | grep -q 'ALL DONE'; then
    $PY benchmarks/bench_ts_window_ref.py --out "$OUT/ref.csv" > "$OUT/ref.log" 2>&1 &
fi
wait
tail -n 1 "$OUT"/*.log
echo "all runs finished"
