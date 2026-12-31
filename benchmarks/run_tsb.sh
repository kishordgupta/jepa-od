#!/bin/sh
# TSB-AD benchmark of the sixteen JEPA versions of TSJEPA (REPORT.md section 7.9): benchmarks/bench_tsb.py for
# every version, trained and untrained, on TSB-AD-M-Eva and TSB-AD-U-Eva, JOBS runs at a time over the GPUs in GPUS.
#   ROOT=<work folder> GPUS=2,5,6,7 JOBS=16 sh benchmarks/run_tsb.sh
# Every run takes a GPU of GPUS on which nobody else computes and gives it up when somebody comes (bench_tsb.py
# --gpus); it is then started again here and continues on another GPU.
# ROOT holds .venv/, pyod/ (the PyOD checkout), ref/TSB-AD/ (a clone, for the file lists), data/tsb/sets/ (TSB-AD-M/
# and TSB-AD-U/) and receives results/tsb/. Finished runs (a log ending in "ALL DONE") are skipped, so the script
# can be restarted. The queue is in order of interest: the default version first, the untrained controls last.
# It also holds the runs of the default version with other seeds, fitted on the whole series, and with constant
# training channels scaled by 1 (--unit-const).
#   QUEUE=confirm ROOT=<work folder> GPUS=2,5,6,7 JOBS=12 sh benchmarks/run_tsb.sh
# runs the confirmation of results/tsb_confirm_plan.md instead (REPORT.md section 7.10): every version, trained and
# untrained, and the control without a network, on the lists M-Tuning, U-Tuning and U-Rest.
#   QUEUE=scjepa ROOT=<work folder> GPUS=2,5,6,7 JOBS=10 sh benchmarks/run_tsb.sh
# runs scjepa of 0.5.1 the same way (ten runs, REPORT.md section 7.13).
#   QUEUE=more ROOT=<work folder> GPUS=2,5,6,7 JOBS=12 sh benchmarks/run_tsb.sh
# runs the ten versions of 0.5.0 on all five lists (REPORT.md section 7.11). They are run with jepa_od.TSJEPAOD of
# ROOT/jepa-od (a copy of this repository), since the PyOD port does not have them. The zero-epoch controls of
# subjepa, straight and motionjepa are not run: they have the network of lewm and the same scores.
#   QUEUE=seven ROOT=<work folder> GPUS=0,2,5,6,7 JOBS=13 sh benchmarks/run_tsb.sh
# runs the seven versions of 0.7.0 the same way (REPORT.md section 7.18); the zero-epoch control of logcosh is
# that of lewm.
#   QUEUE=three ROOT=<work folder> GPUS=0,2,5,6,7 JOBS=30 sh benchmarks/run_tsb.sh
# runs the three versions of December 2026 the same way (REPORT.md section 7.19); each has its own network, so
# each has its own zero-epoch control.
#   QUEUE=four ROOT=<work folder> GPUS=0,2,5,6,7 JOBS=20 GPUOPTS="--idle-mb 600 --max-per-gpu 5" sh benchmarks/run_tsb.sh
# runs the four versions of the middle of December 2026 the same way (REPORT.md section 7.21); tdcare starts from the
# network of lewm, so its zero-epoch control is that of lewm.
#   QUEUE=fourseeds ...   the same four with the seeds 0 and 1 (results/tsb_seeds_plan.md, addendum of 2026-12-15).
#   QUEUE=seeds ROOT=<work folder> GPUS=0,2,5,6,7 JOBS=30 GPUOPTS="--idle-mb 600 --max-per-gpu 6" sh benchmarks/run_tsb.sh
# runs all 37 versions with the seeds 0 and 1, trained and untrained, on all five lists (results/tsb_seeds_plan.md).
#   QUEUE=intact ROOT=<work folder> GPUS=0,2,5,6 JOBS=20 GPUOPTS="--idle-mb 600 --max-per-gpu 7" sh benchmarks/run_tsb.sh
# runs intact-4od-jepa on all five lists with the seeds 42, 0 and 1 (results/tsb_more_plan.md, addendum of
# 2026-12-18): trained with its two `pred` scores, and with zero epochs for the score 'action'. With the score
# 'latent' it starts from the network of lewm and has lewm's scores before training, so that control is lewm's.
# GPUOPTS goes to bench_tsb.py: here a GPU counts as free when no other job holds more than 600 MiB on it, and a
# GPU takes six runs; the other runs of the JOBS wait and start as GPUs become free.
#   QUEUE=ada ROOT=<work folder> GPUS=0,2,5,6 JOBS=40 GPUOPTS="--idle-mb 600 --max-per-gpu 10" sh benchmarks/run_tsb.sh
# runs adajepa on all five lists with the seeds 42, 0 and 1, trained and with zero epochs (results/tsb_more_plan.md,
# addendum of 2026-12-18 for adajepa). The network is fitted on a GPU and the passes that adapt run on one CPU core;
# the three long lists are run in SHARDS (4) parts each, 84 runs in all.
#   QUEUE=late ROOT=<work folder> GPUS=0,2,5,6 JOBS=28 GPUOPTS="--idle-mb 600 --max-per-gpu 7" sh benchmarks/run_tsb.sh
# runs the four versions of the second half of December 2026 on all five lists with the seeds 42, 0 and 1
# (results/tsb_more_plan.md, addendum of 2026-12-24): each trained; apjepa and phasejepa with zero epochs; and
# phasejepa with the `pred` score of its paper, trained and with zero epochs. rewm and migreg start from the network
# of lewm, so their zero-epoch control is that of lewm. 120 runs in all.
#   QUEUE=enddec ROOT=<work folder> GPUS=0,2,5,6 JOBS=28 GPUOPTS="--idle-mb 600 --max-per-gpu 7" sh benchmarks/run_tsb.sh
# runs the four versions of the end of December 2026 on all five lists with the seeds 42, 0 and 1
# (results/tsb_more_plan.md, addendum of 2026-12-31): each trained; atlas without its relational term, trained;
# l2wm and ananke with zero epochs. pireg starts from the network of lejepa and atlas from that of lewm, so their
# zero-epoch controls are the stored ones of those two. 105 runs in all.
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ROOT:-$HOME/jepa-od-gpu}
MORE="ststjepa hepa subjepa straight motionjepa njepa gmmjepa variational phijepa harjepa"
SEVEN="rejepa madjepa hitsjepa sadl lindjepa svreg logcosh"   # version 0.7.0
THREE="scorejepa dpc midjepa"   # December 2026
FOUR="glimpse decjepa strokejepa tdcare"   # the middle of December 2026
INTACT="intact-4od-jepa"   # INTACT carried over to series without actions, after version 0.10.0
ADA="adajepa"   # AdaJEPA: straight, with adaptation while a series is scored
LATE="rewm migreg apjepa phasejepa"   # the second half of December 2026
ENDDEC="pireg atlas l2wm ananke"   # the end of December 2026 (one of the papers is of September)
PROTOTYPE="$MORE scjepa $SEVEN $THREE $FOUR $INTACT $ADA $LATE $ENDDEC"   # the versions that only jepa_od.TSJEPAOD has
GPUS=${GPUS:-0}
OUT=$ROOT/results/tsb
mkdir -p "$OUT/logs"
if [ "$1" = --one ]; then   # one run: list (M or U: the evaluation list; or M-Tuning, U-Tuning, U-Rest), version, kind
    suite=${2%%-*}; split=Eva; v=$3; kind=$4; gpu="--gpus $GPUS"
    case $2 in *-*) split=${2#*-};; esac
    shard=""   # kind@IofN: the I-th of N parts of the list
    case $kind in *@*) shard=${kind#*@}; kind=${kind%@*};; esac
    case $kind in
        trained)   opts="";               tag=${v}_trained_s42_semi;;
        untrained) opts="--epochs 0";     tag=${v}_e0_s42_semi;;
        seed*)     opts="--seed ${kind#seed}"; tag=${v}_trained_s${kind#seed}_semi;;
        e0seed*)   opts="--epochs 0 --seed ${kind#e0seed}"; tag=${v}_e0_s${kind#e0seed}_semi;;
        unsup)     opts="--mode unsup";   tag=${v}_trained_s42_unsup;;
        unitconst)  opts="--unit-const";            tag=${v}_trained_s42_semi_unitconst;;
        unitconst0) opts="--epochs 0 --unit-const"; tag=${v}_e0_s42_semi_unitconst;;
        rawpatch)  opts="--rawpatch --device cpu"; tag=rawpatch_s42_semi; gpu="";;   # no network, on the CPU
        nonorm)    opts="--variant-params instance_norm=0"; tag=${v}_trained_s42_semi_instance_norm0;;   # scjepa
        # intact-4od-jepa with the `pred` score read from its operator; action42 is the seed of the class
        action[0-9]*)   s=${kind#action};   tag=${v}_trained_s${s}_semi_action
                        opts="--seed $s --variant-params pred_score=action --tag $tag";;
        actione0s*)     s=${kind#actione0s}; tag=${v}_e0_s${s}_semi_action
                        opts="--epochs 0 --seed $s --variant-params pred_score=action --tag $tag";;
        # the same after the score was made finite (exploratory, QUEUE=intactfinite)
        finite[0-9]*)   s=${kind#finite};   tag=${v}_trained_s${s}_semi_action_finite
                        opts="--seed $s --variant-params pred_score=action --tag $tag";;
        finitee0s*)     s=${kind#finitee0s}; tag=${v}_e0_s${s}_semi_action_finite
                        opts="--epochs 0 --seed $s --variant-params pred_score=action --tag $tag";;
        # phasejepa with the `pred` score of its paper (the error plus the squared norm); paper42 is the seed of the class
        paper[0-9]*)    s=${kind#paper};    tag=${v}_trained_s${s}_semi_paper
                        opts="--seed $s --variant-params pred_score=paper --tag $tag";;
        papere0s*)      s=${kind#papere0s}; tag=${v}_e0_s${s}_semi_paper
                        opts="--epochs 0 --seed $s --variant-params pred_score=paper --tag $tag";;
        # atlas without its relational term (WEMReg alone); wem42 is the seed of the class
        wem[0-9]*)      s=${kind#wem};      tag=${v}_trained_s${s}_semi_wem
                        opts="--seed $s --variant-params relational_weight=0 --tag $tag";;
        # adajepa: fitted on the GPU, the passes that adapt on one CPU core; ada42 is the seed of the class
        ada[0-9]*)      s=${kind#ada};    tag=${v}_trained_s${s}_semi
                        opts="--seed $s --adapt-device cpu --threads 1";;
        adae0s*)        s=${kind#adae0s}; tag=${v}_e0_s${s}_semi
                        opts="--epochs 0 --seed $s --adapt-device cpu --threads 1";;
        # the scores of whole windows of 0.6.0 (REPORT.md section 7.16); p50: two tokens of 50 timestamps
        win)       tag=${v}_trained_s42_semi_win;     opts="--window-scores --tag $tag"; proto=1;;
        win0)      tag=${v}_e0_s42_semi_win;          opts="--window-scores --epochs 0 --tag $tag"; proto=1;;
        win_p50)   tag=${v}_trained_s42_semi_win_p50; opts="--window-scores --params patch_len=50 --tag $tag"; proto=1;;
        win0_p50)  tag=${v}_e0_s42_semi_win_p50;      opts="--window-scores --epochs 0 --params patch_len=50 --tag $tag"; proto=1;;
        *) echo "unknown kind $kind"; exit 1;;
    esac
    pkg=""   # the ten versions of 0.5.0 are in the prototype only
    case " $PROTOTYPE " in *" $v "*) pkg="--jepa-od $ROOT/jepa-od";; esac
    [ -n "$proto" ] && pkg="--jepa-od $ROOT/jepa-od"
    log=$OUT/logs/$2_${tag}.log
    if [ -n "$shard" ]; then opts="$opts --shard $shard"; log=$OUT/logs/$2_${tag}_part$shard.log; fi
    if tail -n 1 "$log" 2>/dev/null | grep -q 'ALL DONE'; then exit 0; fi
    while :; do
        # numpy's BLAS would take every core in every run for the 640-dimensional products of the window scores
        OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        "$ROOT/.venv/bin/python" -I "$HERE/bench_tsb.py" --pyod "$ROOT/pyod" --data "$ROOT/data/tsb/sets" \
            --lists "$ROOT/ref/TSB-AD/Datasets/File_List" --suite "$suite" --split "$split" --variant "$v" \
            $pkg $gpu $GPUOPTS $opts --out "$OUT" >> "$log" 2>&1
        [ $? -eq 75 ] || exit 0
        sleep 10
    done
fi
JOBS=${JOBS:-3}
FIRST="lejepa kerjepa vicreg lambdajepa ijepa tsjepa tjepa"
FIRST_REST="kerjepa vicreg lambdajepa ijepa tsjepa tjepa"
REST="vjepa vjepa21 cjepa sjepa salt lpjepa lenepa lewm cfjepa"
if [ "$QUEUE" = scjepa_nonorm ]; then   # the ablation of section 7.13: no normalisation of the halves
    for l in M U U-Rest U-Tuning M-Tuning; do echo "$l scjepa nonorm"; done > "$OUT/.queue"
elif [ "$QUEUE" = window ]; then   # version 0.6.0 (REPORT.md section 7.16), the longest lists first
    for k in win win_p50 win0 win0_p50; do for l in M U U-Rest U-Tuning M-Tuning; do echo "$l lejepa $k"; done; done > "$OUT/.queue"
elif [ "$QUEUE" = seven ]; then   # version 0.7.0 (REPORT.md section 7.18), the longest lists first
    {
        for l in U-Rest U M U-Tuning M-Tuning; do for v in $SEVEN; do echo "$l $v trained"; done; done
        for l in U-Rest U M U-Tuning M-Tuning; do
            for v in rejepa madjepa hitsjepa sadl lindjepa svreg; do echo "$l $v untrained"; done
        done
    } > "$OUT/.queue"
elif [ "$QUEUE" = seeds ]; then   # results/tsb_seeds_plan.md: one seed after the other, the untrained controls last
    ALL="lejepa $FIRST_REST $REST $MORE scjepa $SEVEN $THREE"
    SHARED=" subjepa straight motionjepa logcosh "   # they start from the network of lewm: its zero-epoch control
    {
        for s in 0 1; do
            for l in U-Rest U M U-Tuning M-Tuning; do for v in $ALL; do echo "$l $v seed$s"; done; done
        done
        for s in 0 1; do
            for l in U-Rest U M U-Tuning M-Tuning; do
                for v in $ALL; do case "$SHARED" in *" $v "*) ;; *) echo "$l $v e0seed$s";; esac; done
            done
        done
    } > "$OUT/.queue"
elif [ "$QUEUE" = three ]; then   # December 2026 (REPORT.md section 7.19), the longest lists first
    for k in trained untrained; do
        for l in U-Rest U M U-Tuning M-Tuning; do for v in $THREE; do echo "$l $v $k"; done; done
    done > "$OUT/.queue"
elif [ "$QUEUE" = fourseeds ]; then   # the four with the seeds 0 and 1 (results/tsb_seeds_plan.md, addendum)
    {
        for l in U-Rest U M U-Tuning M-Tuning; do for s in 0 1; do for v in $FOUR; do echo "$l $v seed$s"; done; done; done
        for l in U-Rest U M U-Tuning M-Tuning; do
            for s in 0 1; do for v in glimpse decjepa strokejepa; do echo "$l $v e0seed$s"; done; done
        done
    } > "$OUT/.queue"
elif [ "$QUEUE" = intact ]; then   # addendum of 2026-12-18: the seed of the class first, the longest lists first
    {
        for l in U-Rest U M U-Tuning M-Tuning; do
            echo "$l $INTACT trained"; echo "$l $INTACT action42"; echo "$l $INTACT actione0s42"
        done
        for s in 0 1; do
            for l in U-Rest U M U-Tuning M-Tuning; do
                echo "$l $INTACT seed$s"; echo "$l $INTACT action$s"; echo "$l $INTACT actione0s$s"
            done
        done
    } > "$OUT/.queue"
elif [ "$QUEUE" = late ]; then   # addendum of 2026-12-24: the seed of the class first, the longest lists first
    {
        for l in U-Rest U M U-Tuning M-Tuning; do
            for v in $LATE; do echo "$l $v trained"; done
            echo "$l apjepa untrained"; echo "$l phasejepa untrained"
            echo "$l phasejepa paper42"; echo "$l phasejepa papere0s42"
        done
        for s in 0 1; do
            for l in U-Rest U M U-Tuning M-Tuning; do
                for v in $LATE; do echo "$l $v seed$s"; done
                echo "$l apjepa e0seed$s"; echo "$l phasejepa e0seed$s"
                echo "$l phasejepa paper$s"; echo "$l phasejepa papere0s$s"
            done
        done
    } > "$OUT/.queue"
elif [ "$QUEUE" = enddec ]; then   # addendum of 2026-12-31: the seed of the class first, the longest lists first
    {
        for l in U-Rest U M U-Tuning M-Tuning; do
            for v in $ENDDEC; do echo "$l $v trained"; done
            echo "$l atlas wem42"; echo "$l l2wm untrained"; echo "$l ananke untrained"
        done
        for s in 0 1; do
            for l in U-Rest U M U-Tuning M-Tuning; do
                for v in $ENDDEC; do echo "$l $v seed$s"; done
                echo "$l atlas wem$s"; echo "$l l2wm e0seed$s"; echo "$l ananke e0seed$s"
            done
        done
    } > "$OUT/.queue"
elif [ "$QUEUE" = ada ]; then   # addendum of 2026-12-18 for adajepa: the seed of the class first
    SHARDS=${SHARDS:-4}
    for s in 42 0 1; do
        for k in ada adae0s; do
            for l in M U U-Rest; do
                i=1; while [ $i -le $SHARDS ]; do echo "$l $ADA $k$s@${i}of$SHARDS"; i=$((i + 1)); done
            done
            for l in U-Tuning M-Tuning; do echo "$l $ADA $k$s"; done
        done
    done > "$OUT/.queue"
elif [ "$QUEUE" = intactfinite ]; then   # exploratory: the score 'action' after it was made finite, multivariate lists
    for s in 42 0 1; do
        for l in M M-Tuning; do echo "$l $INTACT finite$s"; echo "$l $INTACT finitee0s$s"; done
    done > "$OUT/.queue"
elif [ "$QUEUE" = four ]; then   # the middle of December 2026 (REPORT.md section 7.21), the longest lists first
    {
        for l in U-Rest U M U-Tuning M-Tuning; do for v in $FOUR; do echo "$l $v trained"; done; done
        for l in U-Rest U M U-Tuning M-Tuning; do
            for v in glimpse decjepa strokejepa; do echo "$l $v untrained"; done
        done
    } > "$OUT/.queue"
elif [ "$QUEUE" = scjepa ]; then   # version 0.5.1 (REPORT.md section 7.13)
    for l in M U U-Rest U-Tuning M-Tuning; do echo "$l scjepa trained"; echo "$l scjepa untrained"; done > "$OUT/.queue"
elif [ "$QUEUE" = more ]; then
    {
        for l in M U U-Rest U-Tuning M-Tuning; do for v in $MORE; do echo "$l $v trained"; done; done
        for l in M U U-Rest U-Tuning M-Tuning; do
            for v in ststjepa hepa njepa gmmjepa variational phijepa harjepa; do echo "$l $v untrained"; done
        done
    } > "$OUT/.queue"
elif [ "$QUEUE" = confirm ]; then   # the runs the tests of the plan need first, the longest list first
    LISTS="U-Rest U-Tuning M-Tuning"
    OTHER="kerjepa ijepa tsjepa tjepa vjepa vjepa21 cjepa sjepa salt lpjepa lenepa"
    {
        for l in $LISTS; do
            for v in cfjepa lejepa vicreg lambdajepa lewm; do echo "$l $v trained"; done
            echo "$l lejepa untrained"; echo "$l lejepa rawpatch"
        done
        for l in $LISTS; do for v in $OTHER; do echo "$l $v trained"; done; done
        for l in $LISTS; do for v in cfjepa vicreg lambdajepa lewm $OTHER; do echo "$l $v untrained"; done; done
    } > "$OUT/.queue"
else
{
    for s in M U; do echo "$s lejepa trained"; done
    for s in M U; do echo "$s lejepa untrained"; done
    for v in kerjepa vicreg lambdajepa ijepa tsjepa tjepa $REST; do for s in M U; do echo "$s $v trained"; done; done
    echo "M lejepa unitconst"; echo "M lejepa unitconst0"; echo "U lejepa unitconst0"
    for s in M U; do echo "$s lejepa seed0"; echo "$s lejepa seed1"; echo "$s lejepa unsup"; done
    for v in kerjepa vicreg lambdajepa ijepa tsjepa tjepa $REST; do for s in M U; do echo "$s $v untrained"; done; done
} > "$OUT/.queue"
fi
xargs -P "$JOBS" -n 3 sh "$0" --one < "$OUT/.queue"
rm -f "$OUT/.queue"
echo "all runs finished"
