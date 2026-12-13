"""Tests for MRI dataset discovery and 2D MRI CNN classifier."""
import numpy as np
from PIL import Image

from src.data.mri_dataset import discover_mri_samples, load_mri_slice
from src.models.mri_model import MRIClassifier


def _create_fake_mri_dir(root):
    rng = np.random.default_rng(42)
    for cls, base in [('MCI', 80), ('AD', 180)]:
        for subj in ['s1', 's2']:
            sdir = root / cls / subj
            sdir.mkdir(parents=True, exist_ok=True)
            for idx in range(3):
                arr = np.clip(rng.normal(base, 20, size=(32, 32)), 0, 255).astype(np.uint8)
                Image.fromarray(arr, mode='L').save(sdir / f'slice_{idx}.png')
    return root


def test_discover_mri_samples_groups_subjects(tmp_path):
    mri_root = _create_fake_mri_dir(tmp_path / 'mri')
    df = discover_mri_samples(mri_root, classes=('MCI', 'AD'))
    assert len(df) == 12
    assert df['subject_id'].nunique() == 4
    assert set(df['label'].unique()) == {0, 1}


def test_load_mri_slice_shape_and_range(tmp_path):
    mri_root = _create_fake_mri_dir(tmp_path / 'mri')
    img_path = next(mri_root.rglob('*.png'))
    arr = load_mri_slice(img_path, img_size=64)
    assert arr.shape == (64, 64)
    assert 0.0 <= float(arr.min()) <= float(arr.max()) <= 1.0


def test_mri_classifier_fit_predict_save_load(tmp_path):
    mri_root = _create_fake_mri_dir(tmp_path / 'mri')
    df = discover_mri_samples(mri_root, classes=('MCI', 'AD'))
    model = MRIClassifier(img_size=32, batch_size=4, epochs=2, patience=2)
    model.fit(df['path'].values, df['label'].values,
              df['path'].values[:4], df['label'].values[:4])
    probs = model.predict_proba(df['path'].values)
    assert probs.shape == (len(df),)
    assert ((probs >= 0.0) & (probs <= 1.0)).all()

    ckpt = str(tmp_path / 'mri.pt')
    model.save(ckpt)
    loaded = MRIClassifier.load(ckpt)
    np.testing.assert_allclose(probs, loaded.predict_proba(df['path'].values), atol=1e-5)
