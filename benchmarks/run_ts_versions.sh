#!/bin/sh
# Benchmark of the twelve further JEPA versions of TSJEPAOD (REPORT.md section 7.8):
# 5 seeds, trained and zero-epoch control, two threads per run, JOBS runs at a time.
#   sh benchmarks/run_ts_versions.sh [JOBS]
#   SET=ten sh benchmarks/run_ts_versions.sh [JOBS]     the ten versions of 0.5.0 instead (section 7.11)
#   SET=scjepa sh benchmarks/run_ts_versions.sh 2      scjepa of 0.5.1 (section 7.13)
#   SET=seven sh benchmarks/run_ts_versions.sh [JOBS]   the seven versions of 0.7.0 (section 7.18)
#   SET=three sh benchmarks/run_ts_versions.sh [JOBS]   the three versions of December 2026 (section 7.19)
#   SET=four sh benchmarks/run_ts_versions.sh [JOBS]    the four versions of the middle of December 2026 (section 7.21)
#   SET=intact sh benchmarks/run_ts_versions.sh 3       intact-4od-jepa (results/tsb_more_plan.md, addendum of 2026-12-18)
#   SET=ada sh benchmarks/run_ts_versions.sh 2          adajepa (the same file, addendum of 2026-12-18 for adajepa)
#   SET=late sh benchmarks/run_ts_versions.sh [JOBS]    the four versions of the second half of December 2026 (the
#                                                       same file, addendum of 2026-12-24)
#   SET=enddec sh benchmarks/run_ts_versions.sh [JOBS]  the four versions of the end of December 2026 (the same
#                                                       file, addendum of 2026-12-31)
# Finished runs (a log ending in "ALL DONE") are skipped, so the script can be restarted.
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-.venv/bin/python}
OUT=results/ts_variants
mkdir -p "$OUT"
if [ "$1" = --one ]; then   # one run: version, kind
    v=$2; kind=$3
    if tail -n 1 "$OUT/${v}_${kind}.log" 2>/dev/null | grep -q 'ALL DONE'; then exit 0; fi
    modes=block,forecast
    case $v in lenepa|lewm|cfjepa|hepa|subjepa|straight|motionjepa|scjepa|logcosh|lindjepa|svreg|sadl|midjepa|dpc|scorejepa|strokejepa|tdcare|intact-4od-jepa|adajepa|rewm|migreg|apjepa|phasejepa|atlas|l2wm|ananke) modes=block;; esac
    epochs=
    if [ "$kind" = untrained ]; then epochs="--epochs 0"; fi
    # intact-4od-jepa with the `pred` score read from its operator, trained and with zero epochs
    if [ "$kind" = action ]; then epochs="--variant-params pred_score=action"; fi
    if [ "$kind" = action0 ]; then epochs="--epochs 0 --variant-params pred_score=action"; fi
    # atlas without its relational term (WEMReg alone), trained
    if [ "$kind" = wem ]; then epochs="--variant-params relational_weight=0"; fi
    # phasejepa with the `pred` score of its paper, trained and with zero epochs
    if [ "$kind" = paper ]; then epochs="--variant-params pred_score=paper"; fi
    if [ "$kind" = paper0 ]; then epochs="--epochs 0 --variant-params pred_score=paper"; fi
    exec $PY benchmarks/bench_ts_jepa_final.py --seeds 5 --threads 2 --variant "$v" --modes $modes $epochs \
        --out "$OUT/${v}_${kind}.csv" > "$OUT/${v}_${kind}.log" 2>&1
fi
JOBS=${1:-6}
# longest first
TWELVE="cfjepa cjepa lpjepa lenepa vjepa21 kerjepa lambdajepa vicreg sjepa salt vjepa lewm"
# the ten versions of 0.5.0 (REPORT.md section 7.11); subjepa, straight and motionjepa have the network of lewm,
# so their zero-epoch control is lewm's and is not run again
TEN="hepa njepa phijepa variational gmmjepa ststjepa harjepa motionjepa subjepa straight"
# the seven versions of 0.7.0 (REPORT.md section 7.18); logcosh has the network of lewm, so its zero-epoch
# control is lewm's and is not run again
SEVEN="rejepa madjepa hitsjepa sadl lindjepa svreg logcosh"
if [ "$SET" = enddec ]; then          # the end of December 2026; pireg has the network of lejepa, atlas that of lewm
    printf 'pireg trained\natlas trained\natlas wem\nl2wm trained\nananke trained\n' > "$OUT/.queue"
    printf 'l2wm untrained\nananke untrained\n' >> "$OUT/.queue"
elif [ "$SET" = late ]; then          # the second half of December 2026; rewm and migreg have the network of lewm
    printf 'rewm trained\nmigreg trained\napjepa trained\nphasejepa trained\nphasejepa paper\n' > "$OUT/.queue"
    printf 'apjepa untrained\nphasejepa untrained\nphasejepa paper0\n' >> "$OUT/.queue"
elif [ "$SET" = ada ]; then           # after version 0.10.0: with zero epochs it adapts the network of lewm
    printf 'adajepa trained\nadajepa untrained\n' > "$OUT/.queue"
elif [ "$SET" = intact ]; then        # after version 0.10.0; with the score 'latent' the zero-epoch control is lewm's
    printf 'intact-4od-jepa trained\nintact-4od-jepa action\nintact-4od-jepa action0\n' > "$OUT/.queue"
elif [ "$SET" = four ]; then          # the middle of December 2026 (REPORT.md section 7.21); tdcare has the network of lewm
    printf 'glimpse trained\ndecjepa trained\nstrokejepa trained\ntdcare trained\n' > "$OUT/.queue"
    printf 'glimpse untrained\ndecjepa untrained\nstrokejepa untrained\n' >> "$OUT/.queue"
elif [ "$SET" = three ]; then        # December 2026 (REPORT.md section 7.19): none hides patches
    for k in trained untrained; do for v in scorejepa dpc midjepa; do echo "$v $k"; done; done > "$OUT/.queue"
elif [ "$SET" = seven ]; then
    for v in $SEVEN; do echo "$v trained"; done > "$OUT/.queue"
    for v in rejepa madjepa hitsjepa sadl lindjepa svreg; do echo "$v untrained"; done >> "$OUT/.queue"
elif [ "$SET" = scjepa ]; then      # version 0.5.1 (REPORT.md section 7.13)
    printf 'scjepa trained\nscjepa untrained\n' > "$OUT/.queue"
elif [ "$SET" = ten ]; then
    for v in $TEN; do echo "$v trained"; done > "$OUT/.queue"
    for v in hepa njepa phijepa variational gmmjepa ststjepa harjepa; do echo "$v untrained"; done >> "$OUT/.queue"
else
    for v in $TWELVE; do echo "$v trained"; done > "$OUT/.queue"
    for v in $TWELVE; do echo "$v untrained"; done >> "$OUT/.queue"
fi
xargs -P "$JOBS" -n 2 sh "$0" --one < "$OUT/.queue"
rm -f "$OUT/.queue"
echo "all runs finished"
