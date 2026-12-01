#!/bin/bash
# Step 0 (cat only): download LSUN cat (44.8GB LMDB zip) and export 256px JPEGs to $CAT_DIR.
# CPU job; resumable if requeued. Afterwards rerun the cat line of 1_caption_all.sh.
#   MAX_IMAGES=-1 bash scripts/0_prepare_lsun_cat.sh     # all ~1.66M images instead of 200k
CAT_DIR=${CAT_DIR:-/umbc/rs/pi_donengel/users/jbaker15/lsun_cat}
WORK_DIR=${WORK_DIR:-/umbc/rs/pi_donengel/users/jbaker15/lsun_raw}
sbatch -J prep_cat runpycpu_chip.sh prepare_lsun_cat.py --work_dir $WORK_DIR --out_dir $CAT_DIR \
  --max_images ${MAX_IMAGES:-200000} --delete_zip
