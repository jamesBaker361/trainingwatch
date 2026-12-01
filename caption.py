"""Caption a dataset with BLIP and store a captions-only dataset (row-aligned with the source).

    python caption.py --dataset cifar10                       # all splits, push to jlbaker361/cifar10-blip-captions
    python caption.py --dataset cat --data_dir /path/to/cats
    python caption.py --dataset cifar10 --limit 256 --no_push --save_local captions/cifar10_debug

Progress is appended to a JSONL cache per split, so a requeued slurm job resumes where it stopped.
"""
import argparse
import json
import os
import time

import datasets
import torch
from torch.utils.data import DataLoader, Subset
from transformers import BlipForConditionalGeneration, BlipProcessor

from data import default_captions_repo, load_source, source_splits
from experiment_helpers.gpu_details import print_details


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10")
    p.add_argument("--data_dir", default="", help="image folder for datasets without a hub mirror (cat)")
    p.add_argument("--splits", default="", help="comma-separated; default = train + eval split")
    p.add_argument("--blip_model", default="Salesforce/blip-image-captioning-large")
    p.add_argument("--prompt", default="", help="optional BLIP text prefix, e.g. 'a photograph of'")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=min(4, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 4)
    p.add_argument("--num_beams", type=int, default=3)
    p.add_argument("--max_new_tokens", type=int, default=30)
    p.add_argument("--limit", type=int, default=-1, help="caption only the first N images per split")
    p.add_argument("--cache_dir", default="caption_cache")
    p.add_argument("--repo_id", default="", help="default: jlbaker361/<dataset>-blip-captions")
    p.add_argument("--no_push", action="store_true")
    p.add_argument("--save_local", default="", help="also save_to_disk here")
    return p.parse_args()


def caption_split(args, split, model, processor, device, dtype):
    ds = load_source(args.dataset, split, args.data_dir)
    n = len(ds) if args.limit < 0 else min(args.limit, len(ds))
    os.makedirs(args.cache_dir, exist_ok=True)
    tag = f"{args.dataset}_{split}" + (f"_limit{args.limit}" if args.limit >= 0 else "")
    cache_path = os.path.join(args.cache_dir, tag + ".jsonl")

    done = []
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            done = [json.loads(line)["caption"] for line in f if line.strip()]
    print(f"[{split}] {len(done)}/{n} already captioned ({cache_path})")
    if len(done) >= n:
        return done[:n]

    def collate(rows):
        images = [r["image"].convert("RGB") for r in rows]
        kw = dict(images=images, return_tensors="pt")
        if args.prompt:
            kw["text"] = [args.prompt] * len(images)
        return processor(**kw)

    loader = DataLoader(Subset(ds, range(len(done), n)), batch_size=args.batch_size,
                        num_workers=args.num_workers, collate_fn=collate)
    start = time.time()
    with open(cache_path, "a") as f:
        for i, inputs in enumerate(loader):
            inputs = {k: v.to(device, dtype=dtype if v.is_floating_point() else None) for k, v in inputs.items()}
            with torch.no_grad():
                out = model.generate(**inputs, num_beams=args.num_beams, max_new_tokens=args.max_new_tokens)
            caps = [c.strip() for c in processor.batch_decode(out, skip_special_tokens=True)]
            for c in caps:
                f.write(json.dumps({"caption": c}) + "\n")
            f.flush()
            done.extend(caps)
            if i % 20 == 0:
                rate = (len(done)) / max(time.time() - start, 1e-6)
                print(f"[{split}] {len(done)}/{n}  e.g. {caps[0]!r}  ({rate:.1f} img/s overall)")
    return done[:n]


def main():
    args = parse_args()
    print_details()
    print(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = BlipProcessor.from_pretrained(args.blip_model)
    model = BlipForConditionalGeneration.from_pretrained(args.blip_model, torch_dtype=dtype).to(device).eval()

    splits = [s for s in args.splits.split(",") if s] or source_splits(args.dataset)
    out = datasets.DatasetDict()
    for split in splits:
        caps = caption_split(args, split, model, processor, device, dtype)
        out[split] = datasets.Dataset.from_dict({"caption": caps})
    print(out)

    if args.save_local:
        out.save_to_disk(args.save_local)
        print("saved to", args.save_local)
    if not args.no_push:
        repo = args.repo_id or default_captions_repo(args.dataset)
        out.push_to_hub(repo)
        print("pushed to", repo)


if __name__ == "__main__":
    start = time.time()
    main()
    print(f"all done! {(time.time() - start) / 3600:.2f} hours")
