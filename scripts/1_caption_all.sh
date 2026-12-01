#!/bin/bash
# Caption every dataset with BLIP (one GPU job each). Resumable: rerunning skips finished rows.
# cat needs the image folder from 0_prepare_lsun_cat.sh first (same CAT_DIR).
CAT_DIR=${CAT_DIR:-/umbc/rs/pi_donengel/users/jbaker15/lsun_cat}
for d in cifar10 celebahq church bedroom; do
  sbatch -J cap_$d runpygpu_chip.sh caption.py --dataset $d --batch_size 128
done
sbatch -J cap_cat runpygpu_chip.sh caption.py --dataset cat --data_dir $CAT_DIR --batch_size 128
