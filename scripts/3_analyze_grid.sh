#!/bin/bash
# Per-layer weight comparison for a finished (or in-progress) grid from 2_launch_grid.sh.
# Runs on CPU via slurm. Produces one analysis with all 8 runs, plus one per switch point
# (cond, uncond, cond->uncond, uncond->cond switching at the same epoch), always referenced to always-cond.
#   bash scripts/3_analyze_grid.sh cifar10        # DRY=1 to print commands only
set -e
DATASET=${1:-cifar10}
case $DATASET in cifar10) EPOCHS=${EPOCHS:-500};; *) EPOCHS=${EPOCHS:-100};; esac
ROOT=${ROOT:-/umbc/rs/pi_donengel/users/jbaker15/trainingwatch}
OUT=${OUT:-$ROOT/analysis/$DATASET}
run() { echo "$ROOT/${DATASET}_$1_e${EPOCHS}"; }

ALL="$(run cond) $(run uncond)"
for pct in 25 50 75; do
  n=$((EPOCHS * pct / 100))
  ALL="$ALL $(run cond-${n}_uncond) $(run uncond-${n}_cond)"
  cmd="sbatch -J aw_${DATASET}_$pct runpycpu_chip.sh analyze_weights.py --runs $(run cond) $(run uncond) \
    $(run cond-${n}_uncond) $(run uncond-${n}_cond) --out $OUT/switch_at_$pct --spectral"
  echo $cmd; [ -z "$DRY" ] && eval $cmd
done
cmd="sbatch -J aw_${DATASET}_all runpycpu_chip.sh analyze_weights.py --runs $ALL --out $OUT/all"
echo $cmd; [ -z "$DRY" ] && eval $cmd
