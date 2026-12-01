"""Download LSUN cat (official LMDB release) and export it as a folder of 256px JPEGs for --dataset cat.

    python prepare_lsun_cat.py --work_dir /path/lsun_raw --out_dir /path/lsun_cat --max_images 200000

LSUN cat has ~1.66M images and ships as a 44.8GB zip holding an LMDB of WebP images; the
`imagefolder` loader can't read LMDB, hence this export. Images are resized (short side) and
center-cropped to --resolution, as in the DDPM LSUN setup, then written as
out_dir/<shard>/<index>.jpg with 10k files per shard. Every step is resumable: the download
continues where it stopped, extraction is skipped if done, and existing JPEGs are skipped.
Needs `pip install lmdb` and about 90GB free in work_dir (zip + extracted LMDB; pass
--delete_zip to free 45GB after extraction).
"""
import argparse
import io
import os
import subprocess
import time

from PIL import Image

URL = "http://dl.yf.io/lsun/objects/cat.zip"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--work_dir", required=True, help="where cat.zip is downloaded and extracted")
    p.add_argument("--out_dir", required=True, help="image folder to pass as --data_dir")
    p.add_argument("--max_images", type=int, default=200000, help="-1 = all ~1.66M")
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--quality", type=int, default=95)
    p.add_argument("--url", default=URL)
    p.add_argument("--delete_zip", action="store_true")
    return p.parse_args()


def find_lmdb(root):
    for dirpath, _, files in os.walk(root):
        if "data.mdb" in files:
            return dirpath
    return None


def download_and_extract(args):
    os.makedirs(args.work_dir, exist_ok=True)
    lmdb_dir = find_lmdb(args.work_dir)
    if lmdb_dir:
        print("found LMDB at", lmdb_dir)
        return lmdb_dir
    zip_path = os.path.join(args.work_dir, "cat.zip")
    print("downloading", args.url, "->", zip_path, "(44.8GB, resumable)")
    subprocess.run(["wget", "-c", "-q", "--show-progress", "--progress=dot:giga", "-O", zip_path, args.url],
                   check=True)
    print("extracting ...")
    subprocess.run(["unzip", "-q", "-o", zip_path, "-d", args.work_dir], check=True)
    if args.delete_zip:
        os.remove(zip_path)
    lmdb_dir = find_lmdb(args.work_dir)
    if not lmdb_dir:
        raise SystemExit(f"no data.mdb found under {args.work_dir} after extraction")
    return lmdb_dir


def center_crop_resize(img, res):
    w, h = img.size
    s = res / min(w, h)
    img = img.resize((max(res, round(w * s)), max(res, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - res) // 2, (h - res) // 2
    return img.crop((left, top, left + res, top + res))


def export(args, lmdb_dir):
    try:
        import lmdb
    except ImportError:
        raise SystemExit("pip install lmdb")
    env = lmdb.open(lmdb_dir, readonly=True, lock=False, readahead=False, meminit=False, max_readers=1)
    total = env.stat()["entries"]
    n = total if args.max_images < 0 else min(args.max_images, total)
    print(f"LMDB has {total} images; exporting {n} to {args.out_dir}")
    written = skipped = bad = 0
    t0 = time.time()
    with env.begin(write=False) as txn:
        cur = txn.cursor()
        for i, (_, value) in enumerate(cur):  # LMDB keys are sorted, so the order is deterministic
            if i >= n:
                break
            path = os.path.join(args.out_dir, f"{i // 10000:03d}", f"{i:07d}.jpg")
            if os.path.exists(path):
                skipped += 1
                continue
            try:
                img = Image.open(io.BytesIO(value)).convert("RGB")
            except Exception as e:
                bad += 1
                print(f"skipping undecodable image {i}: {e}")
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            center_crop_resize(img, args.resolution).save(path, quality=args.quality)
            written += 1
            if (written + skipped) % 10000 == 0:
                rate = written / max(time.time() - t0, 1e-6)
                print(f"{written + skipped}/{n}  ({rate:.0f} img/s)")
    print(f"done: wrote {written}, already existed {skipped}, undecodable {bad}")


if __name__ == "__main__":
    a = parse_args()
    export(a, download_and_extract(a))
