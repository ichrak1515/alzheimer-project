"""
splitting.py
------------
Participant-level train / validation / test splitting.

Key design:
  - Splits are done at the PARTICIPANT level (by RID), not at the visit level.
  - This prevents data leakage where different visits of the same person
    appear in both train and test sets.
  - Stratification is performed by the binary label (Converter vs Stable MCI).
"""

from __future__ import annotations

import logging
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

logger = logging.getLogger(__name__)


def participant_split(
    labels_df: pd.DataFrame,
    test_size: float = 0.20,
    val_size: float = 0.10,
    random_state: int = 42,
    stratify: bool = True,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Split participants into train / validation / test sets.

    Splitting is always at the participant level to avoid leakage.

    Parameters
    ----------
    labels_df : pd.DataFrame
        Must have columns: RID, LABEL
    test_size : float
        Fraction of all participants for the held-out test set.
    val_size : float
        Fraction of training participants for validation.
    random_state : int
    stratify : bool
        Whether to stratify by LABEL.

    Returns
    -------
    train_rids, val_rids, test_rids : lists of int (RID)
    """
    rids = labels_df['RID'].values
    labels = labels_df['LABEL'].values

    # ── Step 1: train+val vs test ─────────────────────────────────────────────
    sss_test = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )

    if stratify:
        train_val_idx, test_idx = next(sss_test.split(rids, labels))
    else:
        rng = np.random.default_rng(random_state)
        perm = rng.permutation(len(rids))
        n_test = int(len(rids) * test_size)
        test_idx = perm[:n_test]
        train_val_idx = perm[n_test:]

    rids_tv = rids[train_val_idx]
    labels_tv = labels[train_val_idx]

    # ── Step 2: train vs val ──────────────────────────────────────────────────
    val_frac_of_tv = val_size / (1.0 - test_size)
    val_frac_of_tv = min(max(val_frac_of_tv, 0.05), 0.40)   # clamp

    if stratify and len(np.unique(labels_tv)) > 1:
        sss_val = StratifiedShuffleSplit(
            n_splits=1,
            test_size=val_frac_of_tv,
            random_state=random_state + 1,
        )
        train_idx_rel, val_idx_rel = next(sss_val.split(rids_tv, labels_tv))
    else:
        rng2 = np.random.default_rng(random_state + 1)
        perm2 = rng2.permutation(len(rids_tv))
        n_val = int(len(rids_tv) * val_frac_of_tv)
        val_idx_rel = perm2[:n_val]
        train_idx_rel = perm2[n_val:]

    train_rids = rids_tv[train_idx_rel].tolist()
    val_rids   = rids_tv[val_idx_rel].tolist()
    test_rids  = rids[test_idx].tolist()

    logger.info(
        f'Split: train={len(train_rids)} | val={len(val_rids)} | '
        f'test={len(test_rids)} participants'
    )
    _log_label_dist(labels, rids, train_rids, val_rids, test_rids)
    return train_rids, val_rids, test_rids


def _log_label_dist(labels, rids, train_rids, val_rids, test_rids):
    label_map = dict(zip(rids, labels))

    def rate(split):
        vals = [label_map[r] for r in split if r in label_map]
        if not vals:
            return 0.0
        return np.mean(vals)

    logger.info(
        f'Converter rates – train: {rate(train_rids):.2f} | '
        f'val: {rate(val_rids):.2f} | test: {rate(test_rids):.2f}'
    )


def filter_by_rids(
    df: pd.DataFrame,
    rids: List[int],
    rid_col: str = 'RID',
) -> pd.DataFrame:
    """Return rows whose RID is in `rids`."""
    return df[df[rid_col].isin(rids)].copy()


def filter_arrays_by_rids(
    X: np.ndarray,
    y: np.ndarray,
    all_rids: List[int],
    target_rids: List[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Filter a (N, ...) array by participant RIDs.

    Parameters
    ----------
    X : np.ndarray  shape (N, ...)
    y : np.ndarray  shape (N,)
    all_rids : list of int  – RIDs in the same order as X/y rows
    target_rids : list of int  – desired subset

    Returns
    -------
    X_sub, y_sub
    """
    target_set = set(target_rids)
    idx = [i for i, r in enumerate(all_rids) if r in target_set]
    return X[idx], y[idx]
