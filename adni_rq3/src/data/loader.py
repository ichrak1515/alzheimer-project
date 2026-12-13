"""
loader.py
---------
Loads and merges ADNI CSV files into a unified longitudinal DataFrame.

Expected files in data/raw/:
  - CDR_27Oct2026.csv   : Clinical Dementia Rating scores
  - ITEM.csv            : Neuropsychological battery (ADAS, MMSE, AVLT, ...)

Outputs:
  - merged DataFrame indexed by (RID, VISCODE) with all relevant features
"""

import logging
import os
import re
from pathlib import Path

import pandas as pd
import numpy as np
import yaml

logger = logging.getLogger(__name__)

# ─── Visit-code to approximate month mapping ─────────────────────────────────
VISCODE_ORDER = {
    'bl': 0, 'sc': 0, 'scmri': 0,
    'f': 0,  # some participants have 'f' as initial visit
    'm03': 3, 'm06': 6, 'm12': 12,
    'm18': 18, 'm24': 24, 'm30': 30,
    'm36': 36, 'm42': 42, 'm48': 48,
    'm54': 54, 'm60': 60, 'm66': 66,
    'm72': 72, 'm78': 78, 'm84': 84,
    'm96': 96, 'm108': 108, 'm120': 120,
}


def viscode_to_month(vc: str) -> float:
    """Convert ADNI visit code string to approximate month number."""
    vc = str(vc).lower().strip()
    if vc in VISCODE_ORDER:
        return VISCODE_ORDER[vc]
    # Try to parse mXX pattern
    if vc.startswith('m'):
        try:
            return float(vc[1:])
        except ValueError:
            pass
    return np.nan


def _canonicalize_viscode(vc_series: pd.Series) -> pd.Series:
    """Normalise ADNI visit codes so screening/baseline codes align across tables."""
    norm = vc_series.astype(str).str.lower().str.strip()
    return norm.replace({'sc': 'bl', 'scmri': 'bl', 'f': 'bl'}).astype(object)


def load_cdr(path: str) -> pd.DataFrame:
    """
    Load CDR data.

    Keeps: RID, VISCODE2, VISDATE, CDGLOBAL, CDRSB,
           CDMEMORY, CDORIENT, CDJUDGE, CDCOMMUN, CDHOME, CDCARE
    """
    logger.info(f'Loading CDR from {path}')
    df = pd.read_csv(path, low_memory=False)

    # Normalise column names to uppercase
    df.columns = [c.upper() for c in df.columns]

    keep_cols = ['RID', 'PHASE', 'VISCODE', 'VISCODE2', 'VISDATE',
                 'CDGLOBAL', 'CDRSB',
                 'CDMEMORY', 'CDORIENT', 'CDJUDGE',
                 'CDCOMMUN', 'CDHOME', 'CDCARE']

    # VISCODE2 might not exist in all phases; fall back to VISCODE
    if 'VISCODE2' not in df.columns:
        df['VISCODE2'] = df['VISCODE']

    existing = [c for c in keep_cols if c in df.columns]
    df = df[existing].copy()

    # Normalise visit code (align sc/scmri/f with bl for baseline joins)
    vc_col = 'VISCODE2' if 'VISCODE2' in df.columns else 'VISCODE'
    df['VISIT_MONTH'] = df[vc_col].apply(viscode_to_month)
    df['VISCODE_RAW_NORM'] = df[vc_col].astype(str).str.lower().str.strip()
    df['VISCODE_NORM'] = _canonicalize_viscode(df[vc_col])

    # Cast numerics and convert ADNI missing sentinels (-1, -4) to NaN
    for col in ['CDGLOBAL', 'CDRSB', 'CDMEMORY', 'CDORIENT',
                'CDJUDGE', 'CDCOMMUN', 'CDHOME', 'CDCARE']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df.loc[df[col] < 0, col] = np.nan

    df['RID'] = pd.to_numeric(df['RID'], errors='coerce').astype('Int64')
    df['VISDATE'] = pd.to_datetime(df.get('VISDATE', None), errors='coerce')

    # Prefer explicit 'bl' and valid CDGLOBAL when both sc and bl exist
    df['_bl_prio'] = (df['VISCODE_RAW_NORM'] != 'bl').astype(int)
    df['_na_prio'] = df['CDGLOBAL'].isna().astype(int) if 'CDGLOBAL' in df.columns else 0
    df = (df.sort_values(['RID', 'VISIT_MONTH', '_bl_prio', '_na_prio'])
            .drop_duplicates(['RID', 'VISCODE_NORM'], keep='first')
            .drop(columns=['VISCODE_RAW_NORM', '_bl_prio', '_na_prio']))

    logger.info(f'CDR loaded: {len(df)} rows, {df["RID"].nunique()} participants')
    return df


def _compute_mmse_total(item_df: pd.DataFrame) -> pd.Series:
    """
    Compute MMSE total score from item-level columns in ITEM.csv.
    MMSE items are MMSE_Q1..MMSE_Q30 (binary 0/1 or partial scores).
    """
    mmse_cols = [
        c for c in item_df.columns
        if re.match(r'^MMSE_Q\d+[A-Z]?$', c)
    ]
    if not mmse_cols:
        return pd.Series(np.nan, index=item_df.index)

    # Convert to numeric; 999 and negative ADNI sentinels mean missing
    mmse_data = item_df[mmse_cols].apply(pd.to_numeric, errors='coerce')
    mmse_data = mmse_data.where((mmse_data >= 0) & (mmse_data != 999), np.nan)

    return mmse_data.sum(axis=1, min_count=10)  # require at least 10 items


def _compute_adas_total(item_df: pd.DataFrame) -> pd.Series:
    """
    Compute or retrieve ADAS-Cog 11-item total score.
    Prefers TOTSCORE column; falls back to summing Q-scores.
    """
    if 'TOTSCORE' in item_df.columns:
        ts = pd.to_numeric(item_df['TOTSCORE'], errors='coerce')
        if ts.notna().mean() > 0.3:  # at least 30% non-null
            return ts

    # Sum Q1-Q12 individual scores
    q_cols = [c for c in item_df.columns if c.startswith('ADAS_Q') and
              c.endswith('_TOTSCORE') or
              c in [f'Q{i}SCORE' for i in range(1, 14)]]
    if not q_cols:
        return pd.Series(np.nan, index=item_df.index)

    q_data = item_df[q_cols].apply(pd.to_numeric, errors='coerce')
    return q_data.sum(axis=1, min_count=5)


def load_item(path: str) -> pd.DataFrame:
    """
    Load ITEM.csv (neuropsych battery).

    Computes aggregate scores:
      - MMSE_TOTAL   : Total MMSE (0-30)
      - ADAS_TOTAL   : ADAS-Cog 11 total (0-70)
      - AVLT_T5      : AVLT trial 5 score
      - AVLT_DELAY   : AVLT delayed recall
    """
    logger.info(f'Loading ITEM from {path}')
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.upper() for c in df.columns]

    vc_col = 'VISCODE2' if 'VISCODE2' in df.columns else 'VISCODE'
    derived = {
        'RID': pd.to_numeric(df['RID'], errors='coerce').astype('Int64'),
        'VISIT_MONTH': df[vc_col].apply(viscode_to_month),
        'VISCODE_NORM': _canonicalize_viscode(df[vc_col]),
        'MMSE_TOTAL': _compute_mmse_total(df),
        'ADAS_TOTAL': _compute_adas_total(df),
    }

    def _clean_neuro(series: pd.Series) -> pd.Series:
        s = pd.to_numeric(series, errors='coerce')
        return s.where((s >= 0) & (s != 999), np.nan)

    # AVLT scores
    avlt_t5_cols = [c for c in df.columns if 'AVLT_TRIAL5' in c or
                    'AVLT_T5' in c or c == 'AVLT_TRIAL5INT']
    derived['AVLT_T5'] = _clean_neuro(df[avlt_t5_cols[0]]) if avlt_t5_cols else np.nan

    avlt_delay_cols = [c for c in df.columns if 'AVLT_DELAY' in c and
                       ('INT' in c or 'SCORE' in c)]
    derived['AVLT_DELAY'] = _clean_neuro(df[avlt_delay_cols[0]]) if avlt_delay_cols else np.nan

    # TMT-B time
    tmt_cols = [c for c in df.columns if 'TMT_PTB' in c and 'COMPLETE' in c]
    derived['TMT_B'] = _clean_neuro(df[tmt_cols[0]]) if tmt_cols else np.nan

    # Boston Naming
    bos_cols = [c for c in df.columns if 'BOSNAM' in c and
                ('TOTAL' in c or c == 'BOSNAM_TOTALSCORE')]
    if bos_cols:
        derived['BOSTON_NAMING'] = _clean_neuro(df[bos_cols[0]])
    else:
        bos_item_cols = [c for c in df.columns if c.startswith('BOSNAM_Q')]
        if bos_item_cols:
            bos_data = df[bos_item_cols].apply(pd.to_numeric, errors='coerce')
            bos_data = bos_data.where((bos_data >= 0) & (bos_data != 999), np.nan)
            derived['BOSTON_NAMING'] = bos_data.sum(axis=1, min_count=5)
        else:
            derived['BOSTON_NAMING'] = np.nan

    result = pd.DataFrame(derived, index=df.index)
    # ITEM exports can contain duplicate participant/visit rows. Keep the
    # first source row deterministically so a left join cannot multiply CDR
    # visits; merge_data applies the same safeguard to CDR.
    result = (result.sort_values(['RID', 'VISIT_MONTH'])
                    .drop_duplicates(['RID', 'VISCODE_NORM'], keep='first'))
    logger.info(f'ITEM loaded: {len(result)} rows, {result["RID"].nunique()} participants')
    return result


def load_dxsum(path: str) -> pd.DataFrame | None:
    """
    Optionally load DXSUM (diagnosis summary) for gold-standard labeling.
    Returns None if file not found.

    Relevant column: DXCHANGE (1=CN->CN, 2=MCI->MCI, 3=AD->AD,
                               4=CN->MCI, 5=MCI->AD, 6=CN->AD, ...)
                  or DX_bl, DX for ADNI2+
    """
    if not os.path.exists(path):
        logger.warning(f'DXSUM not found at {path}. Using CDR-based labeling.')
        return None

    logger.info(f'Loading DXSUM from {path}')
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.upper() for c in df.columns]
    df['RID'] = pd.to_numeric(df['RID'], errors='coerce').astype('Int64')
    vc_col = 'VISCODE2' if 'VISCODE2' in df.columns else 'VISCODE'
    df['VISCODE_NORM'] = df[vc_col].str.lower().str.strip()
    df['VISIT_MONTH'] = df['VISCODE_NORM'].apply(viscode_to_month)
    return df


def merge_data(cdr_df: pd.DataFrame, item_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge CDR and ITEM on (RID, VISCODE_NORM).
    Keeps all visits present in CDR; ITEM features are left-joined.
    """
    logger.info('Merging CDR and ITEM data...')

    # Prefer VISIT_MONTH from CDR; normalise VISCODE
    if 'VISCODE_NORM' not in cdr_df.columns:
        vc_col = 'VISCODE2' if 'VISCODE2' in cdr_df.columns else 'VISCODE'
        cdr_df['VISCODE_NORM'] = cdr_df[vc_col].str.lower().str.strip()

    merged = pd.merge(
        cdr_df,
        item_df,
        on=['RID', 'VISCODE_NORM'],
        how='left',
        suffixes=('', '_item')
    )

    # Deduplicate: if same participant+visit appears multiple times, keep first
    merged = merged.drop_duplicates(subset=['RID', 'VISCODE_NORM'])
    merged = merged.sort_values(['RID', 'VISIT_MONTH']).reset_index(drop=True)

    logger.info(f'Merged: {len(merged)} rows, {merged["RID"].nunique()} participants')
    return merged


def load_all(data_dir: str, config: dict | None = None) -> pd.DataFrame:
    """
    Top-level loader: loads all available ADNI files and returns merged DataFrame.

    Parameters
    ----------
    data_dir : str
        Directory containing CDR_*.csv and ITEM.csv
    config : dict, optional
        Configuration dict (from config.yaml)

    Returns
    -------
    pd.DataFrame
        Merged longitudinal ADNI data ready for cohort definition.
    """
    data_dir = Path(data_dir)

    # Locate CDR file
    cdr_files = list(data_dir.glob('CDR*.csv'))
    if not cdr_files:
        raise FileNotFoundError(f'No CDR*.csv found in {data_dir}')
    cdr_df = load_cdr(str(cdr_files[0]))

    # Locate ITEM file
    item_files = list(data_dir.glob('ITEM*.csv'))
    if item_files:
        item_df = load_item(str(item_files[0]))
    else:
        logger.warning('No ITEM.csv found. Proceeding with CDR features only.')
        item_df = pd.DataFrame(columns=['RID', 'VISCODE_NORM', 'VISIT_MONTH'])

    return merge_data(cdr_df, item_df)
