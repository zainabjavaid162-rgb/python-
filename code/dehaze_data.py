"""Paired hazy / ground-truth datasets for O-HAZE style folders.

Expected layout (this is how the project folder is organised):

    <split_dir>/hazy/09_outdoor_hazy.jpg
    <split_dir>/GT/09_outdoor_GT.jpg

A hazy image and its ground truth are paired by the leading number in the file
name, so differences in case or extension ('.jpg' vs '.JPG') do not matter, and
stray duplicates such as '41_outdoor_GT(1).jpg' are ignored automatically.

The photos are very large (roughly 4000 x 2800), so every image is decoded once,
down-scaled so its longer side is at most ``max_side`` pixels, and cached in RAM
as uint8. Training then samples random crops from the cache.
"""
import random
import re
import sys
import warnings
from collections import namedtuple
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

Pair = namedtuple("Pair", ["id", "hazy", "gt"])


# --------------------------------------------------------------------------- #
# Finding image pairs
# --------------------------------------------------------------------------- #
def _child_dir(root: Path, name: str) -> Path:
    """Return root/name, matching the folder name case-insensitively."""
    exact = root / name
    if exact.is_dir():
        return exact
    for child in root.iterdir() if root.is_dir() else []:
        if child.is_dir() and child.name.lower() == name.lower():
            return child
    raise FileNotFoundError(f"Folder '{name}' not found inside '{root}'. "
                            f"Expected the layout <split_dir>/hazy and <split_dir>/GT.")


def _index_folder(folder: Path):
    """Map numeric id -> file path. For duplicate ids the shortest file name wins."""
    files = [p for p in folder.iterdir()
             if p.is_file() and p.suffix.lower() in IMG_EXTS]
    index, skipped = {}, []
    for p in sorted(files, key=lambda p: (len(p.name), p.name)):
        m = re.match(r"(\d+)", p.name)
        if m is None:
            continue
        key = int(m.group(1))
        if key in index:
            skipped.append(p.name)
        else:
            index[key] = p
    return index, skipped


def find_pairs(split_dir, hazy_name="hazy", gt_name="GT"):
    """Return a list of Pair(id, hazy_path, gt_path) sorted by id."""
    split_dir = Path(split_dir).expanduser()
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {split_dir}")
    hazy_idx, hazy_skipped = _index_folder(_child_dir(split_dir, hazy_name))
    gt_idx, gt_skipped = _index_folder(_child_dir(split_dir, gt_name))

    for skipped in (hazy_skipped, gt_skipped):
        if skipped:
            print(f"[data] ignoring duplicate files in {split_dir.name}: {', '.join(skipped)}")
    missing_gt = sorted(set(hazy_idx) - set(gt_idx))
    missing_hazy = sorted(set(gt_idx) - set(hazy_idx))
    if missing_gt:
        print(f"[data] warning: hazy images without ground truth (skipped): {missing_gt}")
    if missing_hazy:
        print(f"[data] warning: ground truth without hazy image (skipped): {missing_hazy}")

    ids = sorted(set(hazy_idx) & set(gt_idx))
    if not ids:
        raise RuntimeError(f"No hazy/GT pairs found under {split_dir}")
    return [Pair(i, hazy_idx[i], gt_idx[i]) for i in ids]


def split_pairs(pairs, val_count, seed, val_ids=None):
    """Hold out ``val_count`` pairs for validation (deterministic given the seed).

    If ``val_ids`` is given (e.g. when resuming a run) exactly that split is used.
    """
    if val_ids is None:
        if val_count < 0 or val_count >= len(pairs):
            raise ValueError(f"--val_count must be in [0, {len(pairs) - 1}], got {val_count}")
        rng = random.Random(seed)
        val_ids = set(rng.sample([p.id for p in pairs], val_count))
    else:
        val_ids = set(val_ids)
    train = [p for p in pairs if p.id not in val_ids]
    val = [p for p in pairs if p.id in val_ids]
    return train, val


# --------------------------------------------------------------------------- #
# Loading and caching
# --------------------------------------------------------------------------- #
def _target_size(size, max_side):
    w, h = size
    if not max_side or max_side <= 0 or max(w, h) <= max_side:
        return w, h
    scale = max_side / max(w, h)
    return max(1, round(w * scale)), max(1, round(h * scale))


def _to_array(img: Image.Image, target):
    if target != img.size:
        img.draft("RGB", target)          # fast DCT-domain down-scaling for JPEGs (no-op otherwise)
    img = img.convert("RGB")
    if img.size != target:
        img = img.resize(target, Image.LANCZOS)
    return np.array(img, dtype=np.uint8)  # copy -> writable array


def load_pair(pair: Pair, max_side: int):
    hazy_img, gt_img = Image.open(pair.hazy), Image.open(pair.gt)
    (hw, hh), (gw, gh) = hazy_img.size, gt_img.size
    if abs(hw / hh - gw / gh) > 0.01:
        raise ValueError(f"Pair {pair.id}: hazy {hazy_img.size} and GT {gt_img.size} have different "
                         f"aspect ratios ({pair.hazy.name} / {pair.gt.name}).")
    target = _target_size(hazy_img.size, max_side)
    return _to_array(hazy_img, target), _to_array(gt_img, target)


def load_pairs(pairs, max_side, desc="loading"):
    """Decode and cache all pairs. Returns a list of dicts {id, hazy, gt} (uint8 HxWx3)."""
    samples = []
    for n, pair in enumerate(pairs, 1):
        hazy, gt = load_pair(pair, max_side)
        samples.append({"id": pair.id, "hazy": hazy, "gt": gt})
        print(f"\r[data] {desc}: {n}/{len(pairs)}", end="", file=sys.stdout, flush=True)
    print()
    return samples


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 -> float32 3xHxW in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float().div_(255.0).contiguous()


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class PatchDataset(Dataset):
    """Random aligned crops (+ flips / 90-degree rotations) from cached image pairs."""

    def __init__(self, samples, crop_size=256, crops_per_image=32, augment=True):
        smallest = min(min(s["hazy"].shape[:2]) for s in samples)
        if crop_size > smallest:
            raise ValueError(f"--crop_size {crop_size} is larger than the smallest cached image side "
                             f"({smallest}px). Lower --crop_size or raise --max_side.")
        self.samples = samples
        self.crop_size = crop_size
        self.crops_per_image = crops_per_image
        self.augment = augment

    def __len__(self):
        return len(self.samples) * self.crops_per_image

    def __getitem__(self, idx):
        s = self.samples[idx % len(self.samples)]
        hazy, gt = s["hazy"], s["gt"]
        h, w = hazy.shape[:2]
        cs = self.crop_size
        top, left = random.randint(0, h - cs), random.randint(0, w - cs)
        hazy = hazy[top:top + cs, left:left + cs]
        gt = gt[top:top + cs, left:left + cs]
        if self.augment:
            k = random.randint(0, 3)
            if k:
                hazy, gt = np.rot90(hazy, k), np.rot90(gt, k)
            if random.random() < 0.5:
                hazy, gt = hazy[:, ::-1], gt[:, ::-1]
        return to_tensor(hazy), to_tensor(gt)


class FullImageDataset(Dataset):
    """Whole cached images for validation / testing. Use batch_size=1 (sizes can differ)."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return to_tensor(s["hazy"]), to_tensor(s["gt"]), s["id"]
