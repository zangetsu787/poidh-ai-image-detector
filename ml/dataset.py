# -*- coding: utf-8 -*-
"""POIDH #323 — datasets & transforms.

Label convention: 1 = AI-generated (fake), 0 = real.

Key design decisions (see ml/docs/data-manifest.md):
  * Training augmentation is MATCHED across classes: random JPEG quality U(60,100) +
    RandomResizedCrop + flip + light color jitter applied identically to fake and real
    images (verified to recover >11 pp cross-generator accuracy vs raw-pixel training).
    Applied in the DataLoader — NOT pre-encoded on disk.
  * webproxy_val re-encoding is a deterministic eval-time transform (seeded per image
    path): random JPEG q in {60,80,95}, PNG re-encode, random resize 256-512, center
    crop. train.py and export_check.py share this exact pipeline.
"""
from __future__ import annotations

import hashlib
import io
import os
import random

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

WEBPROXY_VARIANTS = ("jpeg60", "jpeg80", "jpeg95", "png")


class RandomJpegAug:
    """Re-encode the image as JPEG with random quality in [q_min, q_max] (both classes)."""

    def __init__(self, q_min: int = 60, q_max: int = 100, prob: float = 1.0):
        self.q_min, self.q_max, self.prob = q_min, q_max, prob

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.prob:
            return img
        q = random.randint(self.q_min, self.q_max)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class WebProxyTransform:
    """D3/ELSA-style re-encoding, deterministic per image path (shared by train/export_check)."""

    def __init__(self, img_size: int = 224, seed: int = 323):
        self.img_size = img_size
        self.seed = seed
        self.base = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def _reencode(self, img: Image.Image, variant: str) -> Image.Image:
        buf = io.BytesIO()
        if variant.startswith("jpeg"):
            q = int(variant[4:])
            img.save(buf, format="JPEG", quality=q)
        elif variant == "png":
            img.save(buf, format="PNG")
        else:
            raise ValueError(variant)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    def __call__(self, img: Image.Image, path: str) -> torch.Tensor:
        h = int(hashlib.sha1(path.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(h ^ self.seed)
        variant = rng.choice(WEBPROXY_VARIANTS)
        resize_to = rng.randint(256, 512)
        # Guard: the re-encoded image must be at least img_size on each side
        # before CenterCrop(img_size) (else CenterCrop raises). For the original
        # 224px models resize_to is always in [256,512] >= 224, so behaviour is
        # unchanged; for 384px models this keeps webproxy re-encoding valid.
        if resize_to < self.img_size:
            resize_to = self.img_size
        img = self._reencode(img, variant)
        img = img.resize((resize_to, resize_to), Image.LANCZOS) \
            if img.width != resize_to or img.height != resize_to else img
        img = transforms.CenterCrop(self.img_size)(img)
        return self.base(img)


def build_train_transform(cfg: dict) -> transforms.Compose:
    jpeg = cfg.get("jpeg_aug", {})
    ops = []
    if jpeg.get("enabled", True):
        ops.append(RandomJpegAug(q_min=jpeg.get("q_min", 60),
                                 q_max=jpeg.get("q_max", 100),
                                 prob=jpeg.get("prob", 1.0)))
    rrc = jpeg.get("random_resized_crop", {})
    ops.append(transforms.RandomResizedCrop(
        size=cfg.get("img_size", 224),
        scale=tuple(rrc.get("scale", (0.4, 1.0))),
        ratio=tuple(rrc.get("ratio", (0.75, 1.333))),
    ))
    ops.append(transforms.RandomHorizontalFlip())
    ops.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02))
    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(ops)


def build_eval_transform(img_size: int = 224) -> transforms.Compose:
    # Resize shortest side to at least img_size before CenterCrop (the original
    # 224px recipe used a fixed 256; keep that for 224, use img_size otherwise).
    resize_to = max(256, img_size)
    return transforms.Compose([
        transforms.Resize(resize_to, Image.BILINEAR),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class ForensicsDataset(Dataset):
    """Reads the split manifests emitted by prep.py --prepare.

    Manifest CSV columns: path,label,family,subset,shard,row_idx,real_source,format,split.
    `path` is relative to raw_images/ under data root.
    """

    def __init__(self, manifest_csv: str, data_root: str, transform=None,
                 webproxy: bool = False, webproxy_seed: int = 323,
                 max_samples: int = 0, label_col: str = "label", img_size: int = 224):
        df = pd.read_csv(manifest_csv)
        if max_samples > 0:
            df = df.iloc[:max_samples]
        self.paths = df["path"].astype(str).tolist()
        self.labels = df[label_col].astype(int).tolist()
        self.families = df["family"].astype(str).tolist() if "family" in df else ["" ] * len(self.paths)
        self.root = os.path.join(data_root, "raw_images")
        self.transform = transform or build_eval_transform(img_size)
        self.webproxy = WebProxyTransform(seed=webproxy_seed, img_size=img_size) if webproxy else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = os.path.join(self.root, self.paths[i])
        img = Image.open(p).convert("RGB")
        if self.webproxy is not None:
            x = self.webproxy(img, p)
        else:
            x = self.transform(img)
        return x, self.labels[i], self.paths[i]


def synthetic_sample(seed: int = 0) -> Image.Image:
    """Deterministic synthetic image for smoke tests (no real data needed)."""
    rng = random.Random(seed)
    return Image.new("RGB", (256, 256), (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)))
