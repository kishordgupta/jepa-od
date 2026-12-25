#!/bin/sh
# Three rules for a channel that is constant in the training prefix (results/const_plan.md):
# benchmarks/bench_tsb.py --const-readings, JOBS runs at a time over the GPUs in GPUS.
#   ROOT=<work folder> GPUS=0,2,5,6 JOBS=12 GPUOPTS="--idle-mb 600 --max-per-gpu 7" sh benchmarks/run_const.sh
# ROOT holds .venv/, pyod/ (the PyOD checkout), jepa-od/ (a copy of this repository), data/tsb/sets (TSB-AD),
# data/const/lists (the list M-Const of benchmarks/prepare_const_list.py) and data/real/ (sets/ and lists/ of
# benchmarks/prepare_real_sets.py). It receives results/const/tsb and results/const/real: two folders, because
# benchmarks/eval_tsb.py reads the labels of one data folder. Finished runs (a log ending in "ALL DONE") are skipped.
# Per list (M-Const, M-ASD, M-HAI21, M-HAI22) and seed (42, 0, 1): lejepa, lewm, apjepa and phasejepa, trained.
# 48 runs in all; each one fit gives the `pred` score of the three rules.
#   OUT=<another folder> SEEDS=42 ONLY="--only id_4_ --check" ... sh benchmarks/run_const.sh
# is the check before the queue: one series of each source, one seed, the scores written elsewhere and compared with
# the class.
#   SCORE=multiscale ... sh benchmarks/run_const.sh
# is the addendum of the plan: the same 48 runs fitted with score='multiscale', the three rules read from that score.
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ROOT:-$HOME/jepa-od-gpu}
GPUS=${GPUS:-0}
OUT=${OUT:-$ROOT/results/const}
SEEDS=${SEEDS:-42 0 1}
VERSIONS=${VERSIONS:-lejepa lewm apjepa phasejepa}
SCORE=${SCORE:-pred}
mkdir -p "$OUT/logs"
if [ "$1" = --one ]; then   # one run: list, version, seed
    l=$2; v=$3; s=$4
    tag=${v}_trained_s${s}_semi_const; more=""
    if [ "$SCORE" = multiscale ]; then tag=${v}_trained_s${s}_semi_win_const; more="--window-scores"; fi
    if [ "$l" = M-Const ]; then
        where="--data $ROOT/data/tsb/sets --lists $ROOT/data/const/lists --out $OUT/tsb"
    else
        where="--data $ROOT/data/real/sets --lists $ROOT/data/real/lists --out $OUT/real"
    fi
    log=$OUT/logs/${l}_$tag.log
    if tail -n 1 "$log" 2>/dev/null | grep -q 'ALL DONE'; then exit 0; fi
    while :; do
        OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        "$ROOT/.venv/bin/python" -I "$HERE/bench_tsb.py" --pyod "$ROOT/pyod" --jepa-od "$ROOT/jepa-od" $where \
            --suite M --split "${l#M-}" --variant "$v" --seed "$s" --const-readings $more --gpus "$GPUS" $GPUOPTS \
            --tag "$tag" $ONLY >> "$log" 2>&1
        [ $? -eq 75 ] || exit 0
        sleep 10
    done
fi
JOBS=${JOBS:-3}
{
    for s in $SEEDS; do
        for l in M-HAI22 M-HAI21 M-Const M-ASD; do
            for v in $VERSIONS; do echo "$l $v $s"; done
        done
    done
} > "$OUT/.queue"
xargs -P "$JOBS" -n 3 sh "$0" --one < "$OUT/.queue"
rm -f "$OUT/.queue"
echo "all runs finished"
