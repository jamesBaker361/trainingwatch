#!/bin/bash
# Launch the add/remove-conditioning grid for one dataset.
#   bash scripts/2_launch_grid.sh cifar10            # 8 runs
#   DRY=1 bash scripts/2_launch_grid.sh celebahq     # print the commands only
#
# Runs: always-cond, always-uncond, and cond->uncond / uncond->cond switching at 25/50/75% of training.
set -e
DATASET=${1:-cifar10}
case $DATASET in
  cifar10) EPOCHS=${EPOCHS:-500}; LR=2e-4; BS=128; RUNNER=runpygpu_chip.sh;       SNAP=${SNAP:-25}; EXTRA="";;
  cat)     EPOCHS=${EPOCHS:-100}; LR=2e-5; BS=64;  RUNNER=runpygpu_chip_heavy.sh; SNAP=${SNAP:-10}; EXTRA="--data_dir ${CAT_DIR:-/umbc/rs/pi_donengel/users/jbaker15/lsun_cat}";;
  *)       EPOCHS=${EPOCHS:-100}; LR=2e-5; BS=64;  RUNNER=runpygpu_chip_heavy.sh; SNAP=${SNAP:-10}; EXTRA="";;
esac
# weight snapshots (fp32) for analyze_weights.py: ~175MB each for cifar10, ~570MB at 256px

SCHEDULES=("cond" "uncond")
for pct in 25 50 75; do
  n=$((EPOCHS * pct / 100))
  SCHEDULES+=("cond:$n,uncond" "uncond:$n,cond")
done

ROOT=${ROOT:-/umbc/rs/pi_donengel/users/jbaker15/trainingwatch}
for sched in "${SCHEDULES[@]}"; do
  name="${DATASET}_$(echo $sched | tr ':,' '-_')_e${EPOCHS}"
  cmd="sbatch -J $name $RUNNER train.py --dataset $DATASET --schedule $sched --epochs $EPOCHS \
    --lr $LR --batch_size $BS --repo_id jlbaker361/tw_$name --save_dir $ROOT/$name \
    --project_name trainingwatch_$DATASET --snapshot_interval $SNAP $EXTRA"
  echo $cmd
  [ -z "$DRY" ] && eval $cmd
done
