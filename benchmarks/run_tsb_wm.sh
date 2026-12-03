#!/bin/sh
# World-model controls and budget sweep (benchmarks/bench_tsb_wm.py) on all five TSB-AD lists, JOBS runs at a time
# over the GPUs in GPUS; results in ROOT/results/tsb_wm. Restartable: finished runs (log ends in "ALL DONE") are
# skipped, and a run that gave up its GPU to another job (exit code 75) is started again.
#   ROOT=<work folder> GPUS=0,2,5,6,7 JOBS=16 sh benchmarks/run_tsb_wm.sh
# ROOT holds .venv/, jepa-od/ (a copy of this repository), ref/TSB-AD/ and data/tsb/sets/, as for run_tsb.sh.
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ROOT:-$HOME/jepa-od-gpu}
GPUS=${GPUS:-0}
OUT=$ROOT/results/tsb_wm
mkdir -p "$OUT/logs"
[ -e "$OUT/cache" ] || ln -s ../tsb/cache "$OUT/cache"   # labels and VUS windows, shared with the earlier runs
LARGE="--params d_model=256,n_layers=4,max_train_windows=20000,batch_size=256"
if [ "$1" = --one ]; then   # one run: list (M, U, M-Tuning, U-Tuning, U-Rest) and kind
    suite=${2%%-*}; split=Eva
    case $2 in *-*) split=${2#*-};; esac
    case $3 in
        lejepa-frozen)  opts="--variant lejepa --control frozen";;
        lejepa-shuffle) opts="--variant lejepa --control shuffle --window-scores";;
        lejepa-obs)     opts="--variant lejepa --control obs --window-scores";;
        lejepa-fc)      opts="--variant lejepa --mask-mode forecast --window-scores";;
        lejepa-fc0)     opts="--variant lejepa --mask-mode forecast --epochs 0 --window-scores";;
        lewm)           opts="--variant lewm --rollout --window-scores";;
        lewm0)          opts="--variant lewm --epochs 0 --rollout --window-scores";;
        lewm-frozen)    opts="--variant lewm --control frozen --rollout";;
        lewm-shuffle)   opts="--variant lewm --control shuffle --rollout --window-scores";;
        lewm-obs)       opts="--variant lewm --control obs --rollout --window-scores";;
        lejepa-shuffle-e100) opts="--variant lejepa --control shuffle --epochs 100 --window-scores";;
        lejepa-frozen-e100)  opts="--variant lejepa --control frozen --epochs 100";;
        lejepa-e*)      opts="--variant lejepa --epochs ${3#lejepa-e} --window-scores";;
        lewm-e*)        opts="--variant lewm --epochs ${3#lewm-e} --rollout --window-scores";;
        lejepa-L)       opts="--variant lejepa $LARGE";;
        lejepa-L0)      opts="--variant lejepa --epochs 0 $LARGE";;
        lejepa-L30)     opts="--variant lejepa --epochs 30 $LARGE";;
        lewm-L)         opts="--variant lewm --rollout $LARGE";;
        lewm-L0)        opts="--variant lewm --epochs 0 --rollout $LARGE";;
        lewm-L30)       opts="--variant lewm --epochs 30 --rollout $LARGE";;
        *) echo "unknown kind $3"; exit 1;;
    esac
    log=$OUT/logs/$2_$3.log
    if tail -n 1 "$log" 2>/dev/null | grep -q 'ALL DONE'; then exit 0; fi
    # a second driver may run the same job: skip it while another live process holds it
    lock=$log.lock
    if [ -f "$lock" ] && kill -0 "$(cat "$lock")" 2>/dev/null; then exit 0; fi
    echo $$ > "$lock"
    trap 'rm -f "$lock"' EXIT
    while :; do
        OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        "$ROOT/.venv/bin/python" -I "$HERE/bench_tsb_wm.py" --jepa-od "$ROOT/jepa-od" --pyod "$ROOT/pyod" --data "$ROOT/data/tsb/sets" \
            --lists "$ROOT/ref/TSB-AD/Datasets/File_List" --suite "$suite" --split "$split" --gpus "$GPUS" \
            $opts --out "$OUT" >> "$log" 2>&1
        [ $? -eq 75 ] || break
        sleep 10
    done
    rm -f "$lock"
    exit 0
fi
JOBS=${JOBS:-3}
KINDS=${KINDS:-"lewm lewm0 lewm-frozen lewm-shuffle lewm-obs lejepa-frozen lejepa-shuffle lejepa-obs lejepa-fc lejepa-fc0
    lejepa-e1 lewm-e1 lejepa-e3 lewm-e3 lejepa-e30 lewm-e30 lejepa-L lejepa-L0 lewm-L lewm-L0 lejepa-e100 lewm-e100
    lejepa-L30 lewm-L30"}
QUEUE_FILE=$OUT/.queue.$$   # one per driver: a second driver (other KINDS) may run beside the first
for k in $KINDS; do for l in U-Rest U M M-Tuning U-Tuning; do echo "$l $k"; done; done > "$QUEUE_FILE"
xargs -P "$JOBS" -n 2 sh "$0" --one < "$QUEUE_FILE"
rm -f "$QUEUE_FILE"
echo "all runs finished"
