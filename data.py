"""Dataset registry + loading of (image, caption) pairs.

Captions are produced once by caption.py and stored as a separate captions-only dataset
(one "caption" column per split, row-aligned with the source dataset). At train time we
load the source images and attach the captions column.
"""
import os
from dataclasses import dataclass
from typing import Optional

import datasets
import torch
from torchvision import transforms


@dataclass
class DatasetSpec:
    hf_id: Optional[str]  # None => local imagefolder (pass --data_dir)
    image_column: str
    resolution: int
    unet_preset: str
    train_split: str = "train"
    eval_split: Optional[str] = None  # None => carve a holdout from train
    label_column: Optional[str] = None
    google_reference: str = ""


DATASETS = {
    "cifar10": DatasetSpec("uoft-cs/cifar10", "img", 32, "ddpm-cifar10-32", eval_split="test",
                           label_column="label", google_reference="google/ddpm-cifar10-32"),
    "celebahq": DatasetSpec("korexyz/celeba-hq-256x256", "image", 256, "ddpm-256", eval_split="validation",
                            google_reference="google/ddpm-celebahq-256"),
    "church": DatasetSpec("tglcourse/lsun_church_train", "image", 256, "ddpm-256", eval_split="test",
                          google_reference="google/ddpm-church-256"),
    "bedroom": DatasetSpec("pcuenq/lsun-bedrooms", "image", 256, "ddpm-256", eval_split="test",
                           google_reference="google/ddpm-bedroom-256"),
    # No maintained LSUN-cat mirror on the HF hub: export LSUN cat to a folder of images and
    # pass --data_dir /path/to/cats
    "cat": DatasetSpec(None, "image", 256, "ddpm-256", google_reference="google/ddpm-cat-256"),
}

HOLDOUT_SIZE = 2000  # eval holdout when a dataset has no eval split
HOLDOUT_SEED = 0


def get_spec(name: str) -> DatasetSpec:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {list(DATASETS)}")
    return DATASETS[name]


def load_source(name: str, split: str, data_dir: str = "") -> datasets.Dataset:
    """Load raw images for one split, in a deterministic order (captions are aligned by row)."""
    spec = get_spec(name)
    if spec.hf_id is None:
        if not data_dir:
            raise ValueError(f"dataset {name!r} needs --data_dir pointing at a folder of images")
        exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
        has_images = os.path.isdir(data_dir) and any(
            f.lower().endswith(exts) for _, _, files in os.walk(data_dir) for f in files)
        if not has_images:
            hint = " (run scripts/0_prepare_lsun_cat.sh first)" if name == "cat" else ""
            raise FileNotFoundError(f"no images found under --data_dir {data_dir}{hint}")
        ds = datasets.load_dataset("imagefolder", data_dir=data_dir, split=split)
    else:
        ds = datasets.load_dataset(spec.hf_id, split=split)
    if spec.image_column != "image":
        ds = ds.rename_column(spec.image_column, "image")
    return ds


def source_splits(name: str):
    spec = get_spec(name)
    return [s for s in (spec.train_split, spec.eval_split) if s is not None]


def default_captions_repo(name: str, hf_user: str = "jlbaker361") -> str:
    return f"{hf_user}/{name}-blip-captions"


def load_captions(captions: str, split: str) -> datasets.Dataset:
    """captions: a local save_to_disk path or a hub dataset id."""
    if os.path.exists(captions):
        return datasets.load_from_disk(captions)[split]
    return datasets.load_dataset(captions, split=split)


def load_captioned(name: str, split: str, captions: str, data_dir: str = "",
                   prepend_label: bool = False) -> datasets.Dataset:
    """Return a dataset with columns image, caption (+label if present)."""
    spec = get_spec(name)
    ds = load_source(name, split, data_dir)
    caps = load_captions(captions, split)
    if len(caps) < len(ds):
        print(f"[data] only {len(caps)} captions for {len(ds)} {split} images; truncating images")
        ds = ds.select(range(len(caps)))
    elif len(caps) > len(ds):
        raise ValueError(f"{len(caps)} captions but only {len(ds)} images in {name}/{split}")
    caption_list = caps["caption"]
    if prepend_label and spec.label_column:
        names = ds.features[spec.label_column].names
        labels = ds[spec.label_column]
        caption_list = [f"a photo of a {names[l]}. {c}" for l, c in zip(labels, caption_list)]
    keep = ["image"] + ([spec.label_column] if spec.label_column else [])
    ds = ds.remove_columns([c for c in ds.column_names if c not in keep])
    return ds.add_column("caption", caption_list)


def train_eval_datasets(name: str, captions: str, data_dir: str = "", prepend_label: bool = False):
    spec = get_spec(name)
    train = load_captioned(name, spec.train_split, captions, data_dir, prepend_label)
    if spec.eval_split is not None:
        evald = load_captioned(name, spec.eval_split, captions, data_dir, prepend_label)
    else:
        n = min(HOLDOUT_SIZE, len(train) // 10)
        split = train.train_test_split(test_size=n, seed=HOLDOUT_SEED)
        train, evald = split["train"], split["test"]
    return train, evald


def image_transform(resolution: int, random_flip: bool = True):
    t = [transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
         transforms.CenterCrop(resolution)]
    if random_flip:
        t.append(transforms.RandomHorizontalFlip())
    t += [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    return transforms.Compose(t)


def with_transform(ds: datasets.Dataset, resolution: int, random_flip: bool = True) -> datasets.Dataset:
    tf = image_transform(resolution, random_flip)

    def _apply(batch):
        return {"pixel_values": [tf(img.convert("RGB")) for img in batch["image"]],
                "caption": batch["caption"]}

    return ds.with_transform(_apply)


def collate(examples):
    return {"pixel_values": torch.stack([e["pixel_values"] for e in examples]),
            "caption": [e["caption"] for e in examples]}
