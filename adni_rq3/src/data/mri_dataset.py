"""
mri_dataset.py
--------------
Dataset discovery and DICOM/image loading for Alzheimer's MRI classification
from ``data/archive/Alzheimers disease MRI images``.

Subjects are grouped by ``<CLASS>/<SUBJECT_DIR>`` so train/validation/test
splits never leak MRI slices from the same patient across splits.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {'.dcm', '.jpg', '.jpeg', '.png'}


def discover_mri_samples(
    data_dir: str | Path,
    classes: Sequence[str] = ('MCI', 'AD'),
) -> pd.DataFrame:
    """Discover MRI slices and assign binary/multi-class labels by folder.

    Parameters
    ----------
    data_dir : str or Path
        Root directory containing class subdirectories (e.g. AD, MCI, NC).
    classes : sequence of str
        Ordered class names; index in ``classes`` becomes the integer label.
        For binary MCI vs AD classification, ``('MCI', 'AD')`` assigns
        MCI=0 and AD=1.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f'MRI data directory not found: {root}')

    rows = []
    for label_idx, cls_name in enumerate(classes):
        cls_dir = root / cls_name
        if not cls_dir.is_dir():
            logger.warning('MRI class directory missing: %s', cls_dir)
            continue
        for fpath in sorted(cls_dir.rglob('*')):
            if not fpath.is_file() or fpath.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            rel = fpath.relative_to(cls_dir)
            subj_part = rel.parts[0] if len(rel.parts) > 1 else fpath.stem
            rows.append({
                'path': str(fpath),
                'subject_id': f'{cls_name}/{subj_part}',
                'class_name': cls_name,
                'label': int(label_idx),
                'ext': fpath.suffix.lower(),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f'No MRI images found under {root} for classes={list(classes)}')
    logger.info(
        'Discovered %d MRI slices across %d subjects (%s)',
        len(df), df['subject_id'].nunique(),
        df.groupby('class_name')['subject_id'].nunique().to_dict(),
    )
    return df


def load_mri_slice(path: str | Path, img_size: int = 128) -> np.ndarray:
    """Load a single DICOM or standard image slice as a normalized (H, W) float32 array."""
    fpath = Path(path)
    if fpath.suffix.lower() == '.dcm':
        import pydicom
        ds = pydicom.dcmread(str(fpath))
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=-1)
    else:
        with Image.open(fpath) as img:
            arr = np.asarray(img.convert('L'), dtype=np.float32)

    # Robust intensity normalization (1st-99th percentile) -> [0, 1]
    lo, hi = np.percentile(arr, (1.0, 99.0))
    if hi > lo:
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)

    pil_img = Image.fromarray((arr * 255.0).astype(np.uint8), mode='L')
    pil_img = pil_img.resize((img_size, img_size), resample=Image.BILINEAR)
    return (np.asarray(pil_img, dtype=np.float32) / 255.0)


class MRISliceDataset(Dataset):
    """PyTorch Dataset returning ``(tensor[1, H, W], label_float)`` for MRI slices."""

    def __init__(
        self,
        paths: Sequence[str],
        labels: Sequence[int],
        img_size: int = 128,
        augment: bool = False,
        seed: int = 42,
        cache: dict[str, np.ndarray] | None = None,
    ):
        self.paths = list(paths)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.img_size = img_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.cache = cache if cache is not None else {}

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path = self.paths[idx]
        if path in self.cache:
            img = self.cache[path]
        else:
            img = load_mri_slice(path, img_size=self.img_size)
            self.cache[path] = img
        if self.augment:
            if self.rng.random() < 0.5:
                img = np.fliplr(img).copy()
            gain = float(self.rng.uniform(0.9, 1.1))
            bias = float(self.rng.uniform(-0.05, 0.05))
            img = np.clip(img * gain + bias, 0.0, 1.0)

        tensor = torch.from_numpy(img).unsqueeze(0)  # (1, H, W)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return tensor, label
