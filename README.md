# trainingwatch

Train text-conditional pixel-space DDPMs from scratch on the google/ddpm-* datasets, and switch the
text conditioning **on or off at chosen epochs**: conditional for N epochs then unconditional,
unconditional then conditional, or any sequence of phases.

| `--dataset` | images | reference arch | preset |
|---|---|---|---|
| `cifar10` | `uoft-cs/cifar10` (32px) | google/ddpm-cifar10-32 | `ddpm-cifar10-32` (43.6M) |
| `celebahq` | `korexyz/celeba-hq-256x256` | google/ddpm-celebahq-256 | `ddpm-256` (142M) |
| `church` | `tglcourse/lsun_church_train` | google/ddpm-church-256 | `ddpm-256` |
| `bedroom` | `pcuenq/lsun-bedrooms` | google/ddpm-bedroom-256 | `ddpm-256` |
| `cat` | official LSUN LMDB, exported to a folder by step 0 (`--data_dir`) | google/ddpm-cat-256 | `ddpm-256` |

## How conditioning works

- **Model:** a `UNet2DConditionModel` with the same block layout as the matching google UNet2DModel.
  Its self-attention blocks are replaced by cross-attention blocks, and it has a cross-attention mid block.
- **Text:** a frozen CLIP text encoder (`openai/clip-vit-base-patch32`) encodes the BLIP captions.
- **Unconditional means a null context:** `CLIP("")` by default, or zeros with `--null_mode zeros`.
  The architecture never changes, so conditioning can be added or removed at any epoch.
- **Cond phases** drop each caption to the null context with probability `--p_uncond` (default 0.1),
  so classifier-free guidance still works. **Uncond phases** use the null context for every sample.

## Schedule syntax (`--schedule`)

```
cond                      always conditional
uncond                    always unconditional
cond:100,uncond           cond for epochs 1-100, uncond for the rest of --epochs
uncond:100,cond           the reverse
cond:50,uncond:50,cond    any number of segments; only the last may omit its length
```

## Pipeline

```bash
git submodule update --init                     # experiment_helpers
pip install -r requirements.txt

# 0. cat only: download LSUN cat (44.8GB) and export 200k 256px JPEGs (MAX_IMAGES=-1 for all 1.66M)
bash scripts/0_prepare_lsun_cat.sh
# 1. caption (BLIP-large). Pushes a captions-only dataset to jlbaker361/<dataset>-blip-captions
python caption.py --dataset cifar10             # or: bash scripts/1_caption_all.sh
# 2. train
python train.py --dataset cifar10 --schedule cond:250,uncond --epochs 500 --lr 2e-4 \
    --repo_id jlbaker361/tw_cifar10_c250 --save_dir weights/tw_cifar10_c250
# 3. or launch the whole grid for one dataset on slurm
bash scripts/2_launch_grid.sh cifar10             # DRY=1 to print commands only
```

The grid is always-cond, always-uncond, and cond→uncond and uncond→cond switching at 25, 50 and 75%
of training: 8 runs per dataset.

## What gets logged (wandb)

Every `--val_interval` epochs, at every phase boundary, and at the end, using the EMA weights:

- `val/loss_cond`, `val/loss_uncond`: denoising loss on fixed eval batches (fixed noise and timesteps), with and without captions.
- `val/loss_gain_from_caption`: `loss_uncond - loss_cond`, how much the caption helps.
- `val/eps_cond_vs_uncond_mse`: how much the prediction changes when the caption is given.
- `samples/{uncond,cond,cfg}`: grids with fixed seeds and captions, also saved to `save_dir/samples/`.

Every `--fid_interval` epochs and at phase boundaries:

- `fid/<mode>` against the eval split.
- `clip_score/<mode>`. For `uncond` this is a chance-level floor.

## Per-layer weight analysis

Every run starts from the same init, because `train.py` seeds before building the UNet. Layers can
therefore be compared directly across schedules.

Parameters are grouped by block and component. The `cross_attn_kv` component (`attn2.to_k` and
`attn2.to_v`) holds the only weights that read the text directly. See [weight_stats.py](weight_stats.py)
for the full grouping.

### Live in wandb, every epoch

- `weights/drift_from_init/<group>`
- `weights/epoch_change/<group>`
- `weights/norm/<group>`
- `grads/norm/<group>` and `grads/share/<group>`: per-group gradient norms before clipping, sampled every `--grad_log_every` steps.
- The same keys per component, aggregated over the whole UNet.

### Offline, from snapshots

`train.py` saves fp32 raw weights to `save_dir/snapshots/epoch_XXXXX.safetensors` at epoch 0, every
`--snapshot_interval` epochs, and at every phase switch. Each snapshot is about 175MB for CIFAR and
570MB at 256px. Snapshots stay local and are not uploaded to the hub.

```bash
python analyze_weights.py --runs <run dirs...> --out analysis/x [--spectral]
bash scripts/3_analyze_grid.sh cifar10   # slurm CPU jobs: all runs, plus one comparison per switch point
```

`analyze_weights.py` produces, per component and per layer group:

- **drift from init**
- **change rate**: relative change per epoch
- **divergence from the reference run**: `||W-R||/||R||`, with always-cond as the default reference
- **delta cosine**: whether a layer moved in the same direction as in the reference run
- **stable rank**, with `--spectral`

Results are written as CSVs, small-multiple line plots with each run's switch marked, layer × epoch
heatmaps on a shared color scale, and depth profiles.

## Checkpoints and resume

Checkpoints use the `experiment_helpers` save/load convention: `unet.pt`, `ema.pt`, `optimizer.pt` and
`lr_scheduler.pt` go in `--save_dir`, and are uploaded to `--repo_id`. Rerunning the same command resumes
from the last checkpoint, so slurm `--requeue` works. Add `--load_hf` to resume from the hub copy.

At the end, the EMA UNet and DDIM scheduler are exported in diffusers format to `save_dir/final`.

## Notes

- **CIFAR captions:** BLIP on 32px images gives weak captions. `--prepend_label` prefixes each caption
  with the class name, for example "a photo of a frog. …".
- **Training budget:** google trained CIFAR-10 for 800k steps, about 2000 epochs at batch size 128.
  The grid defaults are smaller (500 epochs CIFAR, 100 epochs at 256px). Override with `EPOCHS=...`.
- **Debugging locally:** `--no_hub` skips all hub uploads. `--unet_preset tiny` and `--limit N`
  (batches per epoch) make runs fast.
- **Tests:** `pytest test_cond_schedule.py test_weight_stats.py` (seconds, CPU)
