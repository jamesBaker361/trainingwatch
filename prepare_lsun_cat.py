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
import shutil
import time
import urllib.request
import zipfile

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
    p.add_argument("--max_attempts", type=int, default=50, help="outer wget -c restarts before giving up")
    p.add_argument("--max_full_downloads", type=int, default=3, help="fresh re-downloads if the zip fails its CRC")
    return p.parse_args()


def find_lmdb(root):
    for dirpath, _, files in os.walk(root):
        if "data.mdb" in files:
            return dirpath
    return None


def remote_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def download(url, zip_path, max_attempts):
    """wget -c in a loop until the file reaches the server's Content-Length (the LSUN server drops connections)."""
    expected = remote_size(url)
    for attempt in range(1, max_attempts + 1):
        have = os.path.getsize(zip_path) if os.path.exists(zip_path) else 0
        if have == expected:
            print(f"download complete ({expected / 1e9:.1f}GB)")
            return
        if have > expected:
            raise SystemExit(f"{zip_path} is larger than the remote file ({have} > {expected}); delete it and rerun")
        print(f"attempt {attempt}: have {have / 1e9:.1f}/{expected / 1e9:.1f}GB, resuming")
        r = subprocess.run(["wget", "-c", "--tries=20", "--retry-connrefused", "--waitretry=30",
                            "--timeout=60", "--read-timeout=120", "--progress=dot:giga", "-O", zip_path, url])
        if r.returncode != 0:
            print(f"wget exited {r.returncode}; retrying in 60s")
            time.sleep(60)
    raise SystemExit(f"download still incomplete after {max_attempts} attempts; rerun to keep resuming")


def extract(zip_path, out_dir):
    """Extract with CRC verification (zipfile raises BadZipFile on a CRC mismatch). Removes partial output on failure."""
    print("extracting (with CRC check) ...")
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            dest = os.path.join(out_dir, info.filename)
            if info.is_dir():
                os.makedirs(dest, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            print(f"  {info.filename} ({info.file_size / 1e9:.1f}GB)")
            try:
                with zf.open(info) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst, 64 * 1024 * 1024)
            except Exception:
                if os.path.exists(dest):
                    os.remove(dest)
                raise


def download_and_extract(args):
    os.makedirs(args.work_dir, exist_ok=True)
    marker = os.path.join(args.work_dir, ".extracted")
    lmdb_dir = find_lmdb(args.work_dir)
    if lmdb_dir and os.path.exists(marker):
        print("found LMDB at", lmdb_dir)
        return lmdb_dir
    zip_path = os.path.join(args.work_dir, "cat.zip")
    for full_download in range(1, args.max_full_downloads + 1):
        print("downloading", args.url, "->", zip_path, "(44.8GB, resumable)")
        download(args.url, zip_path, args.max_attempts)
        try:
            extract(zip_path, args.work_dir)
            break
        except zipfile.BadZipFile as e:
            # Size matched but content didn't: a resumed transfer wrote bad bytes somewhere. Byte ranges
            # can't be checked individually, so start over.
            print(f"corrupt zip ({e}); deleting it and downloading from scratch "
                  f"({full_download}/{args.max_full_downloads})")
            os.remove(zip_path)
    else:
        raise SystemExit(f"zip still corrupt after {args.max_full_downloads} full downloads")
    open(marker, "w").close()  # only trust the LMDB once extraction passed its CRC checks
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
