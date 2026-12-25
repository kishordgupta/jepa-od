#!/bin/sh
# Two real datasets outside TSB-AD, ASD and HAI (results/real_plan.md): benchmarks/bench_tsb.py on the lists M-ASD,
# M-HAI21 and M-HAI22 that benchmarks/prepare_real_sets.py writes, JOBS runs at a time over the GPUs in GPUS.
#   ROOT=<work folder> GPUS=0,2,5,6 JOBS=12 GPUOPTS="--idle-mb 600 --max-per-gpu 7" sh benchmarks/run_real.sh
# ROOT holds .venv/, pyod/ (the PyOD checkout), jepa-od/ (a copy of this repository) and data/real/ (sets/ and
# lists/), and receives results/real/. Finished runs (a log ending in "ALL DONE") are skipped.
# Every run exists in two readings: "shipped", the detector as it is, and "unit", in which a channel that is
# constant in the training prefix is scaled by 1 when the series is scored (bench_tsb.py --unit-const).
# Per reading, list and seed (42, 0, 1): lejepa, lewm, rewm, migreg, apjepa and phasejepa trained; lejepa, lewm,
# apjepa and phasejepa with zero epochs; phasejepa with the `pred` score of its paper, trained and with zero epochs.
# With seed 42 also the default version with the scores of whole windows, and the control without a network
# (raw patches). 228 runs in all.
#   OUT=<another folder> SEEDS=42 ONLY="--only id_1_" ... sh benchmarks/run_real.sh
# is the check before the queue: one series of each list, one seed, the scores written elsewhere.
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ROOT:-$HOME/jepa-od-gpu}
GPUS=${GPUS:-0}
OUT=${OUT:-$ROOT/results/real}
SEEDS=${SEEDS:-42 0 1}
mkdir -p "$OUT/logs"
if [ "$1" = --one ]; then   # one run: list, version, kind, seed, reading
    l=$2; v=$3; kind=$4; s=$5; reading=$6
    suffix=""; extra=""; gpu="--gpus $GPUS"; pkg=""
    if [ "$reading" = unit ]; then suffix=_unit; extra="--unit-const"; fi
    case " rewm migreg apjepa phasejepa " in *" $v "*) pkg="--jepa-od $ROOT/jepa-od";; esac
    case $kind in
        trained)  tag=${v}_trained_s${s}_semi$suffix;       opts="--seed $s";;
        e0)       tag=${v}_e0_s${s}_semi$suffix;            opts="--seed $s --epochs 0";;
        paper)    tag=${v}_trained_s${s}_semi_paper$suffix; opts="--seed $s --variant-params pred_score=paper";;
        papere0)  tag=${v}_e0_s${s}_semi_paper$suffix;      opts="--seed $s --epochs 0 --variant-params pred_score=paper";;
        win)      tag=${v}_trained_s${s}_semi_win$suffix;   opts="--seed $s --window-scores"; pkg="--jepa-od $ROOT/jepa-od";;
        rawpatch) tag=rawpatch_s${s}_semi$suffix;           opts="--seed $s --rawpatch --device cpu"; gpu="";;
        *) echo "unknown kind $kind"; exit 1;;
    esac
    log=$OUT/logs/${l}_$tag.log
    if tail -n 1 "$log" 2>/dev/null | grep -q 'ALL DONE'; then exit 0; fi
    while :; do
        OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        "$ROOT/.venv/bin/python" -I "$HERE/bench_tsb.py" --pyod "$ROOT/pyod" --data "$ROOT/data/real/sets" \
            --lists "$ROOT/data/real/lists" --suite M --split "${l#M-}" --variant "$v" \
            $pkg $gpu $GPUOPTS $opts $extra --tag "$tag" --out "$OUT" $ONLY >> "$log" 2>&1
        [ $? -eq 75 ] || exit 0
        sleep 10
    done
fi
JOBS=${JOBS:-3}
{
    for reading in unit shipped; do
        for s in $SEEDS; do
            for l in M-HAI22 M-HAI21 M-ASD; do
                for v in lejepa lewm rewm migreg apjepa phasejepa; do echo "$l $v trained $s $reading"; done
                echo "$l phasejepa paper $s $reading"
                for v in lejepa lewm apjepa phasejepa; do echo "$l $v e0 $s $reading"; done
                echo "$l phasejepa papere0 $s $reading"
            done
        done
        for l in M-HAI22 M-HAI21 M-ASD; do echo "$l lejepa win 42 $reading"; echo "$l lejepa rawpatch 42 $reading"; done
    done
} > "$OUT/.queue"
xargs -P "$JOBS" -n 5 sh "$0" --one < "$OUT/.queue"
rm -f "$OUT/.queue"
echo "all runs finished"
