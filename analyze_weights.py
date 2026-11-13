"""Compare per-layer weights across runs with different conditioning schedules.

    python analyze_weights.py --runs weights/cifar10_cond_e500 weights/cifar10_uncond_e500 \
        weights/cifar10_cond-250_uncond_e500 weights/cifar10_uncond-250_cond_e500 --out analysis/cifar10

Each run dir must contain snapshots/epoch_XXXXX.safetensors (written by train.py) and run_info.json.
All runs start from the same init (train.py seeds before building the UNet); this is checked.

Metrics (per tensor, then aggregated exactly to layer groups and components, see weight_stats.py):
  within a run
    drift          ||W_t - W_0|| / ||W_0||                    how far the layer has moved from init
    change_rate    ||W_t - W_prev|| / ||W_prev|| / (epochs between snapshots)   how fast it is moving now
    stable_rank    ||W||_F^2 / sigma_max^2  (median over a group's matrices; --spectral)
  against the reference run (--reference, default the first run) at the same epoch
    divergence     ||W_t - R_t|| / ||R_t||
    delta_cosine   cos(W_t - W_0, R_t - W_0)   1 = moved in the same direction as the reference
Outputs: CSVs (tensor/group/component level) and PNG figures in --out.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from weight_stats import component_of, depth_key, group_of, list_snapshots, load_snapshot, COMPONENTS

# Reference categorical palette (fixed order, light mode) and blue sequential ramp.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--labels", nargs="*", default=None, help="default: each run's schedule string")
    p.add_argument("--reference", default="0", help="index or label of the run others are compared against")
    p.add_argument("--out", default="analysis")
    p.add_argument("--spectral", action="store_true", help="also compute stable rank (slower)")
    p.add_argument("--max_epoch", type=int, default=-1)
    return p.parse_args()


def sq(t):
    return float(t.double().pow(2).sum())


def stable_rank(w):
    if w.ndim < 2:
        return np.nan
    m = w.reshape(w.shape[0], -1)
    s = torch.linalg.matrix_norm(m, ord=2).item()
    return float(m.pow(2).sum() / (s * s + 1e-12))


def is_weight(t):
    return torch.is_floating_point(t)


def within_run(label, snaps, init, spectral):
    rows, prev, prev_e = [], None, None
    for e, path in snaps.items():
        W = load_snapshot(path)
        for n, w in W.items():
            if not is_weight(w) or n not in init:
                continue
            r = dict(run=label, epoch=e, tensor=n, group=group_of(n), w2=sq(w), init2=sq(init[n]),
                     dinit2=sq(w - init[n]), prev2=np.nan, dprev2=np.nan, gap=np.nan)
            if prev is not None:
                r.update(prev2=sq(prev[n]), dprev2=sq(w - prev[n]), gap=e - prev_e)
            if spectral:
                r["stable_rank"] = stable_rank(w)
            rows.append(r)
        prev, prev_e = W, e
    return rows


def cross_run(label, snaps, ref_snaps, init, ref_init):
    rows = []
    for e in sorted(set(snaps) & set(ref_snaps)):
        A, R = load_snapshot(snaps[e]), load_snapshot(ref_snaps[e])
        for n, a in A.items():
            if not is_weight(a) or n not in R:
                continue
            da, dr = a - init[n], R[n] - ref_init[n]
            rows.append(dict(run=label, epoch=e, tensor=n, group=group_of(n), dist2=sq(a - R[n]),
                             ref2=sq(R[n]), dot=float((da.double() * dr.double()).sum()), a2=sq(da), r2=sq(dr)))
    return rows


def aggregate(df, level, kind):
    df = df.copy()
    df["component"] = df["group"].map(component_of)
    keys = ["run", "epoch", level]
    if kind == "within":
        agg = df.groupby(keys).agg(w2=("w2", "sum"), init2=("init2", "sum"), dinit2=("dinit2", "sum"),
                                   prev2=("prev2", lambda x: x.sum(min_count=1)),
                                   dprev2=("dprev2", lambda x: x.sum(min_count=1)), gap=("gap", "first"),
                                   **({"stable_rank": ("stable_rank", "median")} if "stable_rank" in df else {}))
        agg["norm"] = np.sqrt(agg["w2"])
        agg["drift"] = np.sqrt(agg["dinit2"] / agg["init2"])
        agg["change_rate"] = np.sqrt(agg["dprev2"] / agg["prev2"]) / agg["gap"]
    else:
        agg = df.groupby(keys).agg(dist2=("dist2", "sum"), ref2=("ref2", "sum"), dot=("dot", "sum"),
                                   a2=("a2", "sum"), r2=("r2", "sum"))
        agg["divergence"] = np.sqrt(agg["dist2"] / agg["ref2"])
        agg["delta_cosine"] = agg["dot"] / np.sqrt(agg["a2"] * agg["r2"] + 1e-30)
    return agg.reset_index()


# ---------------------------------------------------------------- plotting
def _style(plt):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
    })


def _switches(info):
    segs = info.get("segments", [])
    return [s["end"] for s in segs[:-1]]


def small_multiples(df, metric, title, ylabel, runs, colors, infos, path, logy=False, ref=None, hline=None):
    import matplotlib.pyplot as plt
    comps = [c for c in COMPONENTS if c in set(df.component)]
    ncol = 4
    nrow = int(np.ceil(len(comps) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.5 * nrow), sharex=True, squeeze=False)
    for ax, comp in zip(axes.flat, comps):
        sub = df[df.component == comp]
        for run in runs:
            if run == ref:
                continue
            s = sub[sub.run == run].sort_values("epoch").dropna(subset=[metric])
            if len(s):
                ax.plot(s.epoch, s[metric], color=colors[run], label=run, marker="o" if len(s) < 12 else None,
                        markersize=4)
            for x in _switches(infos[run]):
                ax.axvline(x, color=colors[run], linewidth=1, linestyle=(0, (3, 3)), alpha=0.8)
        if hline is not None:
            ax.axhline(hline, color=INK2, linewidth=0.8)
        ax.set_title(comp, loc="left")
        if logy:
            ax.set_yscale("log")
    for ax in list(axes.flat)[len(comps):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title + "   (dashed = that run's conditioning switch)", x=0.01, ha="left", y=1.06,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def heatmaps(df, metric, title, runs, infos, path, log=True):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    groups = sorted(set(df.group), key=depth_key)
    vals = df[metric].replace([np.inf, -np.inf], np.nan).dropna()
    vals = vals[vals > 0] if log else vals
    if not len(vals):
        return
    norm = LogNorm(vals.quantile(0.02), vals.quantile(0.98)) if log else Normalize(vals.min(), vals.max())
    fig, axes = plt.subplots(1, len(runs), figsize=(2.2 + 2.6 * len(runs), 0.18 * len(groups) + 1.6),
                             sharey=True, squeeze=False)
    for ax, run in zip(axes[0], runs):
        piv = df[df.run == run].pivot(index="group", columns="epoch", values=metric).reindex(groups)
        im = ax.imshow(piv.values, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns, rotation=90, fontsize=6)
        for x in _switches(infos[run]):
            if x in list(piv.columns):
                ax.axvline(list(piv.columns).index(x) + 0.5, color=INK, linewidth=1.2)
        ax.set_title(run, loc="left", fontsize=8)
        ax.grid(False)
    axes[0][0].set_yticks(range(len(groups)))
    axes[0][0].set_yticklabels(groups, fontsize=6)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label=metric)
    fig.suptitle(title + "   (black line = conditioning switch; shared color scale)", x=0.01, ha="left",
                 fontweight="bold")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def depth_profile(df, metric, title, runs, colors, path, ref=None):
    import matplotlib.pyplot as plt
    epoch = df.groupby("run").epoch.max().min()
    sub = df[df.epoch == epoch]
    groups = sorted(set(sub.group), key=depth_key)
    fig, ax = plt.subplots(figsize=(max(8, 0.28 * len(groups)), 3.6))
    for run in runs:
        if run == ref:
            continue
        s = sub[sub.run == run].set_index("group").reindex(groups)
        ax.plot(range(len(groups)), s[metric].values, color=colors[run], label=run, marker="o", markersize=4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=90, fontsize=7)
    ax.set_ylabel(metric)
    ax.set_title(f"{title} at epoch {epoch}  (input → output)", loc="left")
    ax.legend(ncol=min(4, len(runs)), loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    infos, snaps = {}, {}
    labels = args.labels or []
    for i, d in enumerate(args.runs):
        info_path = os.path.join(d, "run_info.json")
        info = json.load(open(info_path)) if os.path.exists(info_path) else {}
        label = labels[i] if i < len(labels) else info.get("schedule", os.path.basename(os.path.normpath(d)))
        if label in infos:
            label = f"{label} ({os.path.basename(os.path.normpath(d))})"
        s = list_snapshots(d)
        if args.max_epoch >= 0:
            s = {e: p for e, p in s.items() if e <= args.max_epoch}
        if not s:
            raise SystemExit(f"no snapshots in {d}/snapshots")
        infos[label], snaps[label] = info, s
        print(f"{label}: {len(s)} snapshots, epochs {min(s)}..{max(s)}")
    runs = list(infos)
    if len(runs) > len(SERIES):
        raise SystemExit(f"{len(runs)} runs > {len(SERIES)} distinguishable colors; split into several calls")
    colors = dict(zip(runs, SERIES))
    ref = runs[int(args.reference)] if args.reference.isdigit() else args.reference
    if ref not in runs:
        raise SystemExit(f"reference {ref!r} not in {runs}")

    inits = {r: load_snapshot(snaps[r][min(snaps[r])]) for r in runs}
    for r in runs:
        if 0 not in snaps[r]:
            print(f"WARNING {r}: no epoch-0 snapshot, using epoch {min(snaps[r])} as init")
        diff = max((inits[r][n] - inits[ref][n]).abs().max().item() for n in inits[ref] if n in inits[r])
        if diff > 0:
            print(f"WARNING {r}: init differs from reference (max abs diff {diff:.3g}); "
                  f"delta_cosine uses each run's own init")

    within = pd.DataFrame([row for r in runs for row in within_run(r, snaps[r], inits[r], args.spectral)])
    cross = pd.DataFrame([row for r in runs if r != ref
                          for row in cross_run(r, snaps[r], snaps[ref], inits[r], inits[ref])])
    within.to_csv(os.path.join(args.out, "tensor_within.csv"), index=False)
    cross.to_csv(os.path.join(args.out, "tensor_vs_reference.csv"), index=False)

    out = {}
    for level in ("group", "component"):
        w = aggregate(within, level, "within")
        c = aggregate(cross, level, "cross") if len(cross) else pd.DataFrame()
        w.to_csv(os.path.join(args.out, f"{level}_within.csv"), index=False)
        if len(c):
            c.to_csv(os.path.join(args.out, f"{level}_vs_reference.csv"), index=False)
        out[level] = (w, c)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    wc, cc = out["component"]
    wc["component"] = wc["component"].astype(str)
    small_multiples(wc, "change_rate", "How fast each component is moving", "rel. change / epoch",
                    runs, colors, infos, os.path.join(args.out, "change_rate_by_component.png"), logy=True)
    small_multiples(wc, "drift", "Distance from the shared init", "||W-W0|| / ||W0||",
                    runs, colors, infos, os.path.join(args.out, "drift_by_component.png"))
    if "stable_rank" in wc:
        small_multiples(wc, "stable_rank", "Stable rank (median over matrices)", "stable rank",
                        runs, colors, infos, os.path.join(args.out, "stable_rank_by_component.png"))
    if len(cc):
        small_multiples(cc, "divergence", f"Distance from reference run '{ref}'", "||W-R|| / ||R||",
                        runs, colors, infos, os.path.join(args.out, "divergence_by_component.png"), ref=ref)
        small_multiples(cc, "delta_cosine", f"Update direction vs reference '{ref}'", "cos(ΔW, ΔR)",
                        runs, colors, infos, os.path.join(args.out, "delta_cosine_by_component.png"),
                        ref=ref, hline=0.0)
    wg, cg = out["group"]
    heatmaps(wg.dropna(subset=["change_rate"]), "change_rate", "Per-layer-group change rate", runs, infos,
             os.path.join(args.out, "heatmap_change_rate.png"))
    heatmaps(wg, "drift", "Per-layer-group drift from init", runs, infos,
             os.path.join(args.out, "heatmap_drift.png"), log=False)
    depth_profile(wg, "drift", "Drift from init by depth", runs, colors, os.path.join(args.out, "depth_drift.png"))
    if len(cg):
        others = [r for r in runs if r != ref]
        heatmaps(cg, "divergence", f"Per-layer-group distance from '{ref}'", others, infos,
                 os.path.join(args.out, "heatmap_divergence.png"), log=False)
        depth_profile(cg, "divergence", f"Distance from '{ref}' by depth", runs, colors,
                      os.path.join(args.out, "depth_divergence.png"), ref=ref)

    # text summary at the last common epoch
    e = int(wc.groupby("run").epoch.max().min())
    print(f"\n=== drift from init at epoch {e} ===")
    print(wc[wc.epoch == e].pivot(index="component", columns="run", values="drift")
          .reindex([c for c in COMPONENTS if c in set(wc.component)])[runs].round(4).to_string())
    if len(cc):
        e2 = int(cc.groupby("run").epoch.max().min())
        print(f"\n=== divergence from '{ref}' at epoch {e2} ===")
        print(cc[cc.epoch == e2].pivot(index="component", columns="run", values="divergence")
              .reindex([c for c in COMPONENTS if c in set(cc.component)]).round(4).to_string())
    print(f"\nwrote CSVs and figures to {args.out}")


if __name__ == "__main__":
    main()
