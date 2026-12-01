"""Train a text-conditional pixel-space DDPM from scratch, toggling conditioning on/off by epoch.

    # conditional for 100 epochs, then unconditional for the rest
    python train.py --dataset cifar10 --schedule cond:100,uncond --epochs 200 \
        --repo_id jlbaker361/cifar10-c100-u100 --save_dir weights/cifar10-c100-u100

    # unconditional first, then conditional
    python train.py --dataset cifar10 --schedule uncond:100,cond --epochs 200 ...

See cond_schedule.py for the schedule syntax.
"""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, DDPMScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from torch.utils.data import DataLoader

from cond_schedule import ConditioningSchedule
from data import collate, default_captions_repo, get_spec, train_eval_datasets, with_transform
from models import TextConditioner, build_unet
from sampling import sample, to_grid
from weight_stats import WeightTracker, list_snapshots, load_snapshot, save_snapshot
from experiment_helpers.gpu_details import print_details
from experiment_helpers.init_helpers import default_parser, parse_args
from experiment_helpers.saving_helpers import save_and_load_functions

parser = default_parser({
    "project_name": "trainingwatch",
    "mixed_precision": "fp16",
    "gradient_accumulation_steps": 1,
    "lr": 1e-4,
    "epochs": 200,
    "batch_size": 128,
    "val_interval": 10,  # epochs between cheap evals (val loss, cond-gap, sample grids)
})
parser.add_argument("--dataset", default="cifar10")
parser.add_argument("--data_dir", default="")
parser.add_argument("--captions", default="", help="captions dataset (hub id or local path); default jlbaker361/<dataset>-blip-captions")
parser.add_argument("--prepend_label", action="store_true", help="prefix captions with the class name (cifar10)")
parser.add_argument("--schedule", default="cond", help="e.g. 'cond:100,uncond' or 'uncond:50,cond'")
parser.add_argument("--p_uncond", type=float, default=0.1, help="caption dropout during cond phases (for CFG)")
parser.add_argument("--null_mode", default="empty", choices=["empty", "zeros"])
parser.add_argument("--text_encoder", default="openai/clip-vit-base-patch32")
parser.add_argument("--unet_preset", default="", help="default comes from the dataset")
parser.add_argument("--resolution", type=int, default=-1)
parser.add_argument("--no_flip", action="store_true")
parser.add_argument("--num_workers", type=int, default=min(4, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 4)
parser.add_argument("--lr_warmup_steps", type=int, default=5000)
parser.add_argument("--max_grad_norm", type=float, default=1.0)
parser.add_argument("--ema_decay", type=float, default=0.9999)
parser.add_argument("--num_train_timesteps", type=int, default=1000)
parser.add_argument("--beta_schedule", default="linear")
parser.add_argument("--save_interval", type=int, default=10)
parser.add_argument("--snapshot_interval", type=int, default=10,
                    help="epochs between raw-weight snapshots for analyze_weights.py (0=off); boundaries always saved")
parser.add_argument("--snapshot_dtype", default="float32", choices=["float32", "float16", "bfloat16"])
parser.add_argument("--no_track_weights", action="store_true", help="skip per-layer weight/grad stats in wandb")
parser.add_argument("--grad_log_every", type=int, default=50, help="steps between per-layer grad-norm samples")
parser.add_argument("--no_hub", action="store_true", help="never touch the HF hub (local debugging)")
# evaluation
parser.add_argument("--eval_batch_size", type=int, default=64)
parser.add_argument("--eval_limit", type=int, default=8, help="batches of the eval split for val-loss metrics")
parser.add_argument("--num_inference_steps", type=int, default=50)
parser.add_argument("--guidance_scale", type=float, default=3.0)
parser.add_argument("--num_grid", type=int, default=16, help="images per sample grid")
parser.add_argument("--fid_interval", type=int, default=50, help="epochs between FID/CLIP-score evals (0=off)")
parser.add_argument("--num_fid_samples", type=int, default=1000)
parser.add_argument("--sample_modes", default="uncond,cond,cfg")
parser.add_argument("--clip_score_model", default="openai/clip-vit-base-patch16", help="'none' disables CLIP score")


def make_val_batches(eval_ds, args, resolution):
    """Fixed eval batches (images, captions, noise, timesteps) so metrics are comparable across epochs."""
    loader = DataLoader(with_transform(eval_ds, resolution, random_flip=False), batch_size=args.eval_batch_size,
                        shuffle=False, collate_fn=collate)
    g = torch.Generator().manual_seed(0)
    batches = []
    for i, batch in enumerate(loader):
        if i == args.eval_limit:
            break
        x0 = batch["pixel_values"]
        batches.append(dict(x0=x0, caption=batch["caption"], noise=torch.randn(x0.shape, generator=g),
                            t=torch.randint(0, args.num_train_timesteps, (x0.shape[0],), generator=g)))
    return batches


@torch.no_grad()
def val_metrics(unet, cond, noise_sched, val_batches, device, accelerator):
    """val loss with/without captions, and how much the prediction depends on the caption."""
    lc, lu, gap = [], [], []
    for b in val_batches:
        x0, noise, t = b["x0"].to(device), b["noise"].to(device), b["t"].to(device)
        xt = noise_sched.add_noise(x0, noise, t)
        ctx = cond(b["caption"])
        with accelerator.autocast():
            eps_c = unet(xt, t, encoder_hidden_states=ctx).sample.float()
            eps_u = unet(xt, t, encoder_hidden_states=cond.null(len(ctx))).sample.float()
        lc.append(F.mse_loss(eps_c, noise).item())
        lu.append(F.mse_loss(eps_u, noise).item())
        gap.append(F.mse_loss(eps_c, eps_u).item())
    lc, lu = float(np.mean(lc)), float(np.mean(lu))
    return {"val/loss_cond": lc, "val/loss_uncond": lu, "val/loss_gain_from_caption": lu - lc,
            "val/eps_cond_vs_uncond_mse": float(np.mean(gap))}


def mode_settings(mode, args):
    if mode == "uncond":
        return False, 1.0
    if mode == "cond":
        return True, 1.0
    if mode == "cfg":
        return True, args.guidance_scale
    raise ValueError(mode)


@torch.no_grad()
def generate(unet, cond, ddim, captions, mode, args, device, accelerator, seed):
    use_caption, w = mode_settings(mode, args)
    ctx = cond(captions) if use_caption else cond.null(len(captions))
    g = torch.Generator().manual_seed(seed)
    with accelerator.autocast():
        return sample(unet, ddim, ctx, cond.null(1), guidance_scale=w,
                      num_inference_steps=args.num_inference_steps, generator=g)


class FidEvaluator:
    """FID (vs eval split) per sampling mode + CLIP score for captioned modes. Real stats cached once."""

    def __init__(self, eval_ds, args, resolution, device):
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.multimodal.clip_score import CLIPScore
        n = min(args.num_fid_samples, len(eval_ds))
        self.n = n
        device = torch.device("cpu") if torch.device(device).type == "mps" else device  # MPS lacks float64
        self.device = device
        self.fid = FrechetInceptionDistance(feature=2048, normalize=True, reset_real_features=False).to(device)
        self.clip = None if args.clip_score_model == "none" else \
            CLIPScore(model_name_or_path=args.clip_score_model).to(device)
        sub = eval_ds.select(range(n))
        self.captions = list(sub["caption"])
        loader = DataLoader(with_transform(sub, resolution, random_flip=False), batch_size=args.eval_batch_size,
                            collate_fn=collate)
        for batch in loader:
            self.fid.update(((batch["pixel_values"].to(device) + 1) / 2).clamp(0, 1), real=True)

    @torch.no_grad()
    def __call__(self, unet, cond, ddim, args, device, accelerator):
        out = {}
        for mode in args.sample_modes.split(","):
            self.fid.reset()  # keeps real features
            if self.clip is not None:
                self.clip.reset()
            for i in range(0, self.n, args.eval_batch_size):
                caps = self.captions[i:i + args.eval_batch_size]
                imgs = generate(unet, cond, ddim, caps, mode, args, device, accelerator, seed=10_000 + i).to(self.device)
                self.fid.update(imgs, real=False)
                if self.clip is not None:
                    # for uncond this measures accidental alignment: a floor to compare against
                    self.clip.update((imgs * 255).to(torch.uint8), caps)
            out[f"fid/{mode}"] = self.fid.compute().item()
            if self.clip is not None:
                out[f"clip_score/{mode}"] = self.clip.compute().item()
        return out


def main(args):
    spec = get_spec(args.dataset)
    resolution = args.resolution if args.resolution > 0 else spec.resolution
    preset = args.unet_preset or spec.unet_preset
    captions = args.captions or default_captions_repo(args.dataset)
    schedule = ConditioningSchedule(args.schedule, total_epochs=args.epochs, p_uncond=args.p_uncond)

    api, accelerator, device = init_run(args)
    accelerator.print(schedule)

    # ---------------- data
    train_ds, eval_ds = train_eval_datasets(args.dataset, captions, args.data_dir, args.prepend_label)
    accelerator.print(f"train {len(train_ds)}  eval {len(eval_ds)}  resolution {resolution}  preset {preset}")
    train_loader = DataLoader(with_transform(train_ds, resolution, random_flip=not args.no_flip),
                              batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              collate_fn=collate, drop_last=True, persistent_workers=args.num_workers > 0)

    # ---------------- models
    cond = TextConditioner(args.text_encoder, null_mode=args.null_mode).to(device)
    unet = build_unet(preset, cross_attention_dim=cond.dim, sample_size=resolution).to(device)
    accelerator.print(f"unet params: {sum(p.numel() for p in unet.parameters()) / 1e6:.1f}M")
    noise_sched = DDPMScheduler(num_train_timesteps=args.num_train_timesteps, beta_schedule=args.beta_schedule,
                                clip_sample=True)
    ddim = DDIMScheduler.from_config(noise_sched.config)

    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(min(len(train_loader), args.limit if args.limit > 0 else 1e18)
                                / args.gradient_accumulation_steps)
    lr_sched = get_scheduler("constant_with_warmup", optimizer, num_warmup_steps=args.lr_warmup_steps,
                             num_training_steps=steps_per_epoch * args.epochs)
    ema = EMAModel(unet.parameters(), decay=args.ema_decay, use_ema_warmup=True, power=3 / 4)

    # ---------------- resume (experiment_helpers convention: local save_dir, or --load_hf)
    save, load = save_and_load_functions(
        {"unet.pt": unet, "ema.pt": ema, "optimizer.pt": optimizer, "lr_scheduler.pt": lr_sched},
        args.save_dir, api, args.repo_id)
    start_epoch = load(args.load_hf)
    ema.to(device)
    accelerator.print(f"starting at epoch {start_epoch}")

    unet, optimizer, train_loader, lr_sched = accelerator.prepare(unet, optimizer, train_loader, lr_sched)
    global_step = (start_epoch - 1) * steps_per_epoch

    # ---------------- weight tracking: epoch-0 snapshot (the init all runs share) + live per-layer stats
    tracker = None
    if accelerator.is_main_process:
        raw = accelerator.unwrap_model(unet)
        with open(os.path.join(args.save_dir, "run_info.json"), "w") as f:
            json.dump({"schedule": args.schedule, "epochs": args.epochs, "p_uncond": args.p_uncond,
                       "dataset": args.dataset, "preset": preset, "null_mode": args.null_mode,
                       "segments": [vars(sg) for sg in schedule.segments]}, f, indent=2)
        snaps = list_snapshots(args.save_dir)
        if args.snapshot_interval > 0 and 0 not in snaps and start_epoch == 1:
            save_snapshot(raw, args.save_dir, 0, getattr(torch, args.snapshot_dtype))
            snaps = list_snapshots(args.save_dir)
        if not args.no_track_weights:
            init_state = load_snapshot(snaps[0]) if 0 in snaps else None
            tracker = WeightTracker(raw, init_state)

    # ---------------- eval setup (main process only)
    val_batches, fid_eval, grid_captions = None, None, None
    if accelerator.is_main_process:
        val_batches = make_val_batches(eval_ds, args, resolution)
        grid_captions = list(eval_ds.select(range(min(args.num_grid, len(eval_ds))))["caption"])
        os.makedirs(os.path.join(args.save_dir, "samples"), exist_ok=True)
        with open(os.path.join(args.save_dir, "grid_captions.json"), "w") as f:
            json.dump(grid_captions, f, indent=2)

    def evaluate(epoch, with_fid):
        nonlocal fid_eval
        if not accelerator.is_main_process:
            return
        raw = accelerator.unwrap_model(unet)
        raw.eval()
        ema.store(raw.parameters())
        ema.copy_to(raw.parameters())
        t0 = time.time()
        logs = {"epoch": epoch, "phase_is_cond": int(schedule.phase(epoch) == "cond")}
        logs.update(val_metrics(raw, cond, noise_sched, val_batches, device, accelerator))
        tracker = _wandb(accelerator)
        for mode in args.sample_modes.split(","):
            imgs = generate(raw, cond, ddim, grid_captions, mode, args, device, accelerator, seed=0)
            grid = to_grid(imgs)
            grid.save(os.path.join(args.save_dir, "samples", f"epoch{epoch:05d}_{mode}.png"))
            if tracker is not None:
                import wandb
                logs[f"samples/{mode}"] = wandb.Image(grid, caption=" | ".join(grid_captions[:4]))
        if with_fid:
            if fid_eval is None:
                fid_eval = FidEvaluator(eval_ds, args, resolution, device)
            logs.update(fid_eval(raw, cond, ddim, args, device, accelerator))
        ema.restore(raw.parameters())
        raw.train()
        logs["eval_seconds"] = time.time() - t0
        accelerator.print({k: v for k, v in logs.items() if not k.startswith("samples/")})
        accelerator.log(logs, step=global_step)

    # ---------------- train
    unet.train()
    prev_phase = schedule.phase(start_epoch - 1) if start_epoch > 1 else None
    for epoch in range(start_epoch, args.epochs + 1):
        phase, p_drop = schedule.phase(epoch), schedule.drop_prob(epoch)
        if phase != prev_phase:
            accelerator.print(f"=== epoch {epoch}: entering phase '{phase}' (p_drop={p_drop}) ===")
        prev_phase = phase
        losses, grad_norms, t0 = [], [], time.time()
        for b, batch in enumerate(train_loader):
            if b == args.limit:
                break
            with accelerator.accumulate(unet):
                x0 = batch["pixel_values"]
                ctx = cond(batch["caption"], drop_prob=p_drop)
                noise = torch.randn_like(x0)
                t = torch.randint(0, args.num_train_timesteps, (x0.shape[0],), device=x0.device)
                xt = noise_sched.add_noise(x0, noise, t)
                pred = unet(xt, t, encoder_hidden_states=ctx).sample
                loss = F.mse_loss(pred.float(), noise.float())
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(unet.parameters(), args.max_grad_norm)
                    grad_norms.append(float(grad_norm))
                    if tracker is not None and global_step % args.grad_log_every == 0:
                        tracker.record_grads(accelerator.unwrap_model(unet), float(grad_norm), args.max_grad_norm)
                optimizer.step()
                lr_sched.step()
                optimizer.zero_grad(set_to_none=True)
            if accelerator.sync_gradients:
                ema.step(accelerator.unwrap_model(unet).parameters())
                global_step += 1
            losses.append(loss.detach().item())

        logs = {"train/loss": float(np.mean(losses)), "train/loss_std": float(np.std(losses)),
                "train/grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
                "train/p_drop": p_drop, "train/phase_is_cond": int(phase == "cond"),
                "train/lr": lr_sched.get_last_lr()[0], "train/ema_decay": ema.cur_decay_value or 0.0,
                "epoch": epoch}
        if tracker is not None:
            logs.update(tracker.epoch_logs(accelerator.unwrap_model(unet)))
        accelerator.log(logs, step=global_step)
        accelerator.print(f"epoch {epoch} [{phase}] loss {np.mean(losses):.4f}  {time.time() - t0:.0f}s")

        last = epoch == args.epochs
        boundary = schedule.is_boundary(epoch)
        if epoch % args.val_interval == 0 or boundary or last:
            with_fid = args.fid_interval > 0 and (epoch % args.fid_interval == 0 or boundary or last)
            evaluate(epoch, with_fid)
        if accelerator.is_main_process and args.snapshot_interval > 0 and (
                epoch % args.snapshot_interval == 0 or boundary or last):
            save_snapshot(accelerator.unwrap_model(unet), args.save_dir, epoch, getattr(torch, args.snapshot_dtype))
        if accelerator.is_main_process and (epoch % args.save_interval == 0 or boundary or last):
            save(epoch + 1)  # experiment_helpers stores the epoch to resume *from*
        accelerator.wait_for_everyone()

    # ---------------- export EMA weights in diffusers format
    if accelerator.is_main_process:
        raw = accelerator.unwrap_model(unet)
        ema.copy_to(raw.parameters())
        out = os.path.join(args.save_dir, "final")
        raw.save_pretrained(os.path.join(out, "unet"))
        ddim.save_pretrained(os.path.join(out, "scheduler"))
        with open(os.path.join(out, "conditioning.json"), "w") as f:
            json.dump({"text_encoder": args.text_encoder, "null_mode": args.null_mode, "schedule": args.schedule,
                       "p_uncond": args.p_uncond, "dataset": args.dataset, "captions": captions}, f, indent=2)
        try:
            api.upload_folder(folder_path=out, path_in_repo="final", repo_id=args.repo_id)
        except Exception as e:
            print("failed to upload final model", e)
    accelerator.end_training()


class _NoHub:
    def __getattr__(self, name):
        return lambda *a, **k: print(f"[no_hub] skipped {name}")


def init_run(args):
    """Like experiment_helpers.init_helpers.repo_api_init, but safe on every rank under multi-GPU."""
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from huggingface_hub import HfApi
    accelerator = Accelerator(log_with="wandb", mixed_precision=args.mixed_precision,
                              gradient_accumulation_steps=args.gradient_accumulation_steps)
    set_seed(123)
    api = _NoHub() if args.no_hub else HfApi()
    if accelerator.is_main_process:
        accelerator.init_trackers(project_name=args.project_name, config=vars(args),
                                  init_kwargs={"wandb": {"name": os.path.basename(os.path.normpath(args.save_dir))}})
        try:
            api.create_repo(args.repo_id, exist_ok=True)
        except Exception as e:
            print("hf hub error", e)
    accelerator.wait_for_everyone()
    return api, accelerator, accelerator.device


def _wandb(accelerator):
    try:
        return accelerator.get_tracker("wandb", unwrap=True)
    except Exception:
        return None


if __name__ == "__main__":
    print_details()
    _start = time.time()
    _args = parse_args(parser)
    print(_args)
    main(_args)
    print(f"all done! {(time.time() - _start) / 3600:.2f} hours")
