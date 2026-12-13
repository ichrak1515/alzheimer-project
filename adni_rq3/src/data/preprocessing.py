"""
preprocessing.py
----------------
Feature engineering and preprocessing for ADNI RQ3.

Steps:
  1. Select feature columns from merged longitudinal DataFrame
  2. Impute missing values (median for numeric, mode for categorical)
  3. Normalise continuous features (StandardScaler)
  4. Encode categorical features
  5. Build baseline (T0) feature matrix and longitudinal sequence tensors

Data-leakage guarantee:
  - Scalers are fit ONLY on the training set and applied to val/test.
  - Labels are derived from follow-up visits (see cohort.py).
"""

from __future__ import annotations

import logging
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

logger = logging.getLogger(__name__)

# ── Default feature groups ────────────────────────────────────────────────────

CDR_FEATURES = [
    'CDGLOBAL', 'CDRSB',
    'CDMEMORY', 'CDORIENT', 'CDJUDGE',
    'CDCOMMUN', 'CDHOME', 'CDCARE',
]

NEURO_FEATURES = [
    'MMSE_TOTAL', 'ADAS_TOTAL',
    'AVLT_T5', 'AVLT_DELAY',
    'BOSTON_NAMING', 'TMT_B',
]

DEMO_FEATURES = [
    'AGE', 'PTEDUCAT', 'PTGENDER_num', 'APOE4',
]

ALL_FEATURES = CDR_FEATURES + NEURO_FEATURES + DEMO_FEATURES


def get_available_features(df: pd.DataFrame,
                            feature_list: List[str]) -> List[str]:
    """Return only the feature columns that exist in df."""
    available = [f for f in feature_list if f in df.columns]
    missing = [f for f in feature_list if f not in df.columns]
    if missing:
        logger.warning(f'Features not found in data: {missing}')
    return available


def build_baseline_features(
    long_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extract T0 (baseline / first visit) features for each participant.

    Parameters
    ----------
    long_df : pd.DataFrame
        Longitudinal data with columns RID, VISIT_MONTH, feature cols, LABEL.
    labels_df : pd.DataFrame
        One row per participant: RID, LABEL.
    feature_cols : list of str, optional
        Feature columns to include. Defaults to ALL_FEATURES.

    Returns
    -------
    X_bl : pd.DataFrame
        Baseline features indexed by RID.
    y : pd.Series
        Binary labels indexed by RID.
    """
    if feature_cols is None:
        feature_cols = get_available_features(long_df, ALL_FEATURES)

    # Take the first complete visit row. groupby.first() combines the first
    # non-null value from different visits and can leak future measurements.
    baseline = (long_df.sort_values(['RID', 'VISIT_MONTH'])
                      .drop_duplicates('RID', keep='first')
                      .copy())

    # Keep only labeled participants
    labeled_rids = labels_df['RID'].values
    baseline = baseline[baseline['RID'].isin(labeled_rids)].copy()

    # Drop pre-existing LABEL column to avoid merge conflict
    if 'LABEL' in baseline.columns:
        baseline = baseline.drop(columns=['LABEL'])

    # Merge labels
    baseline = baseline.merge(labels_df[['RID', 'LABEL']], on='RID', how='left')

    # Select features
    feat_cols = [c for c in feature_cols if c in baseline.columns]
    X_bl = baseline.set_index('RID')[feat_cols]
    y = baseline.set_index('RID')['LABEL'].astype(int)

    logger.info(f'Baseline features: {X_bl.shape[0]} participants, '
                f'{X_bl.shape[1]} features')
    return X_bl, y


def build_sequence_features(
    long_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    max_seq_len: int = 10,
    landmark_month: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """
    Build padded 3-D array of shape (N, T, F) for LSTM/GRU.

    For each participant the sequence consists of VISITS BEFORE conversion
    (i.e. no post-conversion label leakage). The label comes from cohort.py.

    Parameters
    ----------
    long_df : pd.DataFrame
    labels_df : pd.DataFrame
    feature_cols : list of str
    max_seq_len : int
        Maximum sequence length; shorter sequences are zero-padded at the END.

    Returns
    -------
    X_seq : np.ndarray  (N, max_seq_len, F)
    masks  : np.ndarray (N, max_seq_len)  – 1 = real data, 0 = padding
    y      : np.ndarray (N,)
    rids   : list of int
    """
    if feature_cols is None:
        feature_cols = get_available_features(long_df, ALL_FEATURES)

    feat_cols = [c for c in feature_cols if c in long_df.columns]
    F = len(feat_cols)

    labeled_rids = labels_df['RID'].values
    label_map = dict(zip(labels_df['RID'], labels_df['LABEL']))

    long_df = long_df.sort_values(['RID', 'VISIT_MONTH'])
    long_df = long_df[long_df['RID'].isin(labeled_rids)].copy()

    rids, X_list, masks_list, y_list = [], [], [], []

    for rid, group in long_df.groupby('RID'):
        group = group.sort_values('VISIT_MONTH')
        label_row = labels_df.loc[labels_df['RID'] == rid].iloc[0]
        # When landmarking is enabled, restrict BOTH converters and stable
        # participants to the exact same observation window [bl, bl + landmark_month]
        # so sequence length cannot leak outcome/censoring status.
        if landmark_month is not None:
            bl_month = group['VISIT_MONTH'].iloc[0]
            group = group[group['VISIT_MONTH'] <= bl_month + landmark_month]
        # Conversion and later visits are outcome-defining information. Keep
        # only baseline/pre-conversion visits for converters.
        conversion_month = label_row.get('CONVERSION_MONTH', np.nan)
        if pd.notna(conversion_month):
            group = group[group['VISIT_MONTH'] < conversion_month]
        if group.empty:
            continue
        vals = group[feat_cols].values.astype(np.float32)
        T_actual = min(len(vals), max_seq_len)

        # Pad or truncate
        seq = np.zeros((max_seq_len, F), dtype=np.float32)
        mask = np.zeros(max_seq_len, dtype=np.float32)
        seq[:T_actual] = vals[:T_actual]
        mask[:T_actual] = 1.0

        rids.append(int(rid))
        X_list.append(seq)
        masks_list.append(mask)
        y_list.append(int(label_map[rid]))

    X_seq = np.stack(X_list, axis=0)      # (N, T, F)
    masks = np.stack(masks_list, axis=0)   # (N, T)
    y = np.array(y_list, dtype=np.int64)  # (N,)

    logger.info(f'Sequence data: {X_seq.shape[0]} participants, '
                f'max_seq_len={max_seq_len}, features={F}')
    return X_seq, masks, y, rids


class FeaturePipeline:
    """
    Fit-on-train, transform-on-all preprocessing pipeline.

    Imputes → Scales → returns numpy arrays.
    Fit ONLY on training data to prevent data leakage.
    """

    def __init__(self):
        self.imputer = SimpleImputer(strategy='median')
        self.scaler = StandardScaler()
        self.feature_names_: List[str] = []
        self._fitted = False

    def fit(self, X_train: pd.DataFrame) -> 'FeaturePipeline':
        """Fit imputer and scaler on training data."""
        # SimpleImputer drops all-missing columns by default. Select the same
        # observed columns explicitly so tabular and sequence paths share a
        # stable schema and never disagree about feature count.
        observed = X_train.columns[X_train.notna().any(axis=0)]
        self.feature_names_ = list(observed)
        if not self.feature_names_:
            raise ValueError('No features have any observed training values.')
        X_arr = self.imputer.fit_transform(X_train[self.feature_names_])
        self.scaler.fit(X_arr)
        self._fitted = True
        logger.info(f'FeaturePipeline fitted on {X_train.shape[0]} samples, '
                    f'{len(self.feature_names_)} features.')
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform new data using fitted imputer and scaler."""
        if not self._fitted:
            raise RuntimeError('Call fit() before transform().')
        X = X[self.feature_names_]          # enforce column order
        X_arr = self.imputer.transform(X)
        return self.scaler.transform(X_arr)

    def fit_transform(self, X_train: pd.DataFrame) -> np.ndarray:
        self.fit(X_train)
        return self.transform(X_train)

    def transform_sequences(self, X_seq: np.ndarray) -> np.ndarray:
        """
        Apply the same imputer + scaler to a 3-D sequence array (N, T, F).
        NaN values in X_seq are replaced with the median from training.
        """
        if not self._fitted:
            raise RuntimeError('Call fit() before transform_sequences().')
        N, T, F = X_seq.shape
        flat = X_seq.reshape(-1, F)

        # Replace NaN with median
        for j in range(F):
            col = flat[:, j]
            nan_mask = np.isnan(col)
            if nan_mask.any():
                flat[nan_mask, j] = self.imputer.statistics_[j]

        flat_scaled = self.scaler.transform(flat)
        return flat_scaled.reshape(N, T, F).astype(np.float32)
