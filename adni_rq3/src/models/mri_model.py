"""
mri_model.py
------------
Compact 2D CNN classifier for MRI slice-level and subject-aggregated
AD vs MCI classification.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.mri_dataset import MRISliceDataset

logger = logging.getLogger(__name__)


class _MRIConvNet(nn.Module):
    """Lightweight 4-stage 2D CNN for grayscale brain MRI slices."""

    def __init__(self, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.75),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x)).squeeze(-1)


class MRIClassifier:
    """Wrapper around _MRIConvNet with fit / predict_proba / save / load."""

    def __init__(
        self,
        img_size: int = 128,
        batch_size: int = 16,
        epochs: int = 35,
        patience: int = 10,
        lr: float = 1e-3,
        dropout: float = 0.4,
        random_state: int = 42,
        slice_cache: Optional[dict[str, np.ndarray]] = None,
    ):
        self.img_size = img_size
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.lr = lr
        self.dropout = dropout
        self.random_state = random_state

        self.name = 'MRI_CNN'
        self.net_: Optional[_MRIConvNet] = None
        self.device_ = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_losses_: list = []
        self.val_losses_: list = []
        self.best_epoch_: int = 0
        self._slice_cache: dict[str, np.ndarray] = slice_cache if slice_cache is not None else {}

    def _eval_loader(self, loader: DataLoader, criterion: nn.Module) -> float:
        self.net_.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(self.device_), yb.to(self.device_)
                logits = self.net_(xb)
                total += criterion(logits, yb).item() * len(yb)
                count += len(yb)
        return total / max(count, 1)

    def fit(
        self,
        train_paths,
        train_labels,
        val_paths=None,
        val_labels=None,
    ) -> 'MRIClassifier':
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.net_ = _MRIConvNet(dropout=self.dropout).to(self.device_)
        y_arr = np.asarray(train_labels)
        pos_weight = torch.tensor(
            [(y_arr == 0).sum() / max((y_arr == 1).sum(), 1)],
            dtype=torch.float32,
        ).to(self.device_)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            self.net_.parameters(), lr=self.lr, weight_decay=1e-3
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=4, factor=0.5
        )

        train_ds = MRISliceDataset(
            train_paths, train_labels, img_size=self.img_size,
            augment=True, seed=self.random_state, cache=self._slice_cache,
        )
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        val_loader = None
        if val_paths is not None and val_labels is not None and len(val_paths) > 0:
            val_ds = MRISliceDataset(
                val_paths, val_labels, img_size=self.img_size,
                augment=False, cache=self._slice_cache,
            )
            val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

        best_val = float('inf')
        best_state = None
        no_improve = 0
        self.train_losses_ = []
        self.val_losses_ = []

        for epoch in range(self.epochs):
            self.net_.train()
            running, count = 0.0, 0
            for xb, yb in train_loader:
                xb, yb = xb.to(self.device_), yb.to(self.device_)
                optimizer.zero_grad()
                logits = self.net_(xb)
                loss = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), max_norm=5.0)
                optimizer.step()
                running += loss.item() * len(yb)
                count += len(yb)

            avg_train = running / max(count, 1)
            self.train_losses_.append(avg_train)

            if val_loader is not None:
                val_loss = self._eval_loader(val_loader, criterion)
                self.val_losses_.append(val_loss)
                scheduler.step(val_loss)

                if val_loss < best_val - 1e-4:
                    best_val = val_loss
                    best_state = {k: v.cpu().clone() for k, v in self.net_.state_dict().items()}
                    self.best_epoch_ = epoch + 1
                    no_improve = 0
                else:
                    no_improve += 1

                if no_improve >= self.patience:
                    logger.info('MRI_CNN early stopping at epoch %d (best=%d)',
                                epoch + 1, self.best_epoch_)
                    break

        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    def predict_proba(self, paths) -> np.ndarray:
        self.net_.eval()
        ds = MRISliceDataset(
            paths, np.zeros(len(paths)), img_size=self.img_size,
            augment=False, cache=self._slice_cache,
        )
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=False)
        probs = []
        with torch.no_grad():
            for xb, _ in loader:
                logits = self.net_(xb.to(self.device_))
                probs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(probs, axis=0)

    def predict(self, paths, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(paths) >= threshold).astype(int)

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'state_dict': self.net_.state_dict(),
            'hparams': {
                'img_size': self.img_size,
                'batch_size': self.batch_size,
                'epochs': self.epochs,
                'patience': self.patience,
                'lr': self.lr,
                'dropout': self.dropout,
            },
        }, path)
        logger.info(f'Saved {self.name} to {path}')

    @classmethod
    def load(cls, path: str) -> 'MRIClassifier':
        ck = torch.load(path, map_location='cpu')
        obj = cls(**ck['hparams'])
        obj.net_ = _MRIConvNet(dropout=obj.dropout)
        obj.net_.load_state_dict(ck['state_dict'])
        obj.net_.eval()
        return obj
