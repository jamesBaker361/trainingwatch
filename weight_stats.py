"""Per-layer weight bookkeeping shared by train.py (live wandb logging) and analyze_weights.py (offline).

Parameter names are grouped two ways:
  group     block + component, e.g. "down1.cross_attn_kv", "mid.resnet", "up2.self_attn"  (~30-40 groups)
  component component only, e.g. "cross_attn_kv"  (aggregated over the whole UNet)

Components inside a cross-attention block:
  self_attn       attn1.*                  image-to-image attention
  cross_attn_kv   attn2.to_k / attn2.to_v  the only weights that read the text context directly
  cross_attn_qo   attn2.to_q / attn2.to_out
  ff              transformer feed-forward
  attn_io         norms / proj_in / proj_out around the transformer
Elsewhere: resnet, resample (down/upsamplers), and the stems conv_in, time_embedding, conv_out (incl. its norm).

Group-level norms are exact Frobenius norms over all tensors in the group (sums of squares, not averages).
"""
import os
import re
from collections import OrderedDict, defaultdict
from typing import Dict, Iterable, Tuple

import torch

COMPONENTS = ("conv_in", "time_embedding", "resnet", "self_attn", "cross_attn_kv", "cross_attn_qo", "ff",
              "attn_io", "resample", "conv_out")


def group_of(name: str) -> str:
    parts = name.split(".")
    head = parts[0]
    if head in ("down_blocks", "up_blocks"):
        block, rest = f"{head[:-7]}{parts[1]}", parts[2:]
    elif head == "mid_block":
        block, rest = "mid", parts[1:]
    elif head in ("conv_norm_out", "conv_out"):
        return "conv_out"
    else:  # conv_in, time_embedding, ...
        return head
    kind = rest[0]
    if kind == "attentions":
        if "attn2" in rest:
            comp = "cross_attn_kv" if ("to_k" in rest or "to_v" in rest) else "cross_attn_qo"
        elif "attn1" in rest:
            comp = "self_attn"
        elif "ff" in rest:
            comp = "ff"
        else:
            comp = "attn_io"
    elif kind == "resnets":
        comp = "resnet"
    else:
        comp = "resample"
    return f"{block}.{comp}"


def component_of(group: str) -> str:
    return group.split(".", 1)[1] if "." in group else group


def depth_key(group: str) -> Tuple:
    """Sort groups input->output through the UNet: conv_in, time_embedding, down0.., mid, up0.., conv_out."""
    block = group.split(".")[0]
    comp = component_of(group)
    ci = COMPONENTS.index(comp) if comp in COMPONENTS else len(COMPONENTS)
    if block == "conv_in":
        return (0, 0, ci)
    if block == "time_embedding":
        return (1, 0, ci)
    m = re.match(r"(down|up)(\d+)", block)
    if m:
        return (2 if m.group(1) == "down" else 4, int(m.group(2)), ci)
    if block == "mid":
        return (3, 0, ci)
    if block == "conv_out":
        return (5, 0, ci)
    return (6, 0, ci)


def tensor_names_by_group(names: Iterable[str]) -> "OrderedDict[str, list]":
    by = defaultdict(list)
    for n in names:
        by[group_of(n)].append(n)
    return OrderedDict(sorted(by.items(), key=lambda kv: depth_key(kv[0])))


# ---------------------------------------------------------------- snapshots
SNAPSHOT_DIR = "snapshots"


def snapshot_path(save_dir: str, epoch: int) -> str:
    return os.path.join(save_dir, SNAPSHOT_DIR, f"epoch_{epoch:05d}.safetensors")


def save_snapshot(model: torch.nn.Module, save_dir: str, epoch: int, dtype=torch.float32):
    """Raw (non-EMA) weights. float32 by default: per-epoch updates are ~1e-3 relative, below fp16 precision."""
    from safetensors.torch import save_file
    os.makedirs(os.path.join(save_dir, SNAPSHOT_DIR), exist_ok=True)
    sd = {k: v.detach().to("cpu", dtype).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, snapshot_path(save_dir, epoch), metadata={"epoch": str(epoch)})


def list_snapshots(save_dir: str) -> Dict[int, str]:
    d = os.path.join(save_dir, SNAPSHOT_DIR)
    if not os.path.isdir(d):
        return {}
    out = {}
    for f in os.listdir(d):
        m = re.match(r"epoch_(\d+)\.safetensors$", f)
        if m:
            out[int(m.group(1))] = os.path.join(d, f)
    return dict(sorted(out.items()))


def load_snapshot(path: str) -> Dict[str, torch.Tensor]:
    from safetensors.torch import load_file
    return {k: v.float() for k, v in load_file(path).items()}


# ---------------------------------------------------------------- live tracking during training
class WeightTracker:
    """Cheap per-group statistics logged to wandb every epoch.

    weights/drift_from_init/<group>   ||W_t - W_0|| / ||W_0||
    weights/epoch_change/<group>      ||W_t - W_{t-1}|| / ||W_{t-1}||   (how fast the group is moving)
    weights/norm/<group>              ||W_t||
    grads/norm/<group>                mean pre-clip gradient norm over sampled steps this epoch
    grads/share/<group>               that group's share of the total squared gradient norm
    The same keys with <component> instead of <group> aggregate over the whole UNet.
    """

    def __init__(self, model: torch.nn.Module, init_state: Dict[str, torch.Tensor] = None):
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.groups = tensor_names_by_group(names)
        params = dict(model.named_parameters())
        self.init = init_state or {n: params[n].detach().float().cpu().clone() for n in names}
        self.prev = {n: params[n].detach().float().cpu().clone() for n in names}
        self._grad_sq = defaultdict(float)
        self._grad_count = 0

    @staticmethod
    def _sum_sq(t):
        return float(t.double().pow(2).sum())

    @torch.no_grad()
    def record_grads(self, model: torch.nn.Module, total_norm_preclip: float = None, max_norm: float = None):
        """Call right after clip_grad_norm_. Clipping scales all grads uniformly, so we undo it exactly."""
        scale = 1.0
        if total_norm_preclip is not None and max_norm is not None and total_norm_preclip > max_norm:
            scale = total_norm_preclip / max_norm
        params = dict(model.named_parameters())
        for g, names in self.groups.items():
            s = sum(self._sum_sq(params[n].grad) for n in names if params[n].grad is not None)
            self._grad_sq[g] += s * scale ** 2
        self._grad_count += 1

    @torch.no_grad()
    def epoch_logs(self, model: torch.nn.Module) -> Dict[str, float]:
        params = dict(model.named_parameters())
        logs = {}
        comp = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])  # w^2, init^2, d_init^2, prev^2, d_prev^2
        for g, names in self.groups.items():
            acc = [0.0] * 5
            for n in names:
                w = params[n].detach().float().cpu()
                acc[0] += self._sum_sq(w)
                acc[1] += self._sum_sq(self.init[n])
                acc[2] += self._sum_sq(w - self.init[n])
                acc[3] += self._sum_sq(self.prev[n])
                acc[4] += self._sum_sq(w - self.prev[n])
                self.prev[n] = w.clone()
            c = comp[component_of(g)]
            for i in range(5):
                c[i] += acc[i]
            logs.update(self._fmt(g, acc))
        for c, a in comp.items():
            logs.update(self._fmt(c, a))
        if self._grad_count:
            total = sum(self._grad_sq.values()) or 1.0
            comp_g = defaultdict(float)
            for g, s in self._grad_sq.items():
                logs[f"grads/norm/{g}"] = (s / self._grad_count) ** 0.5
                logs[f"grads/share/{g}"] = s / total
                comp_g[component_of(g)] += s
            for c, s in comp_g.items():
                logs[f"grads/norm/{c}"] = (s / self._grad_count) ** 0.5
                logs[f"grads/share/{c}"] = s / total
        self._grad_sq.clear()
        self._grad_count = 0
        return logs

    @staticmethod
    def _fmt(key, a):
        eps = 1e-12
        return {f"weights/norm/{key}": a[0] ** 0.5,
                f"weights/drift_from_init/{key}": (a[2] / (a[1] + eps)) ** 0.5,
                f"weights/epoch_change/{key}": (a[4] / (a[3] + eps)) ** 0.5}
