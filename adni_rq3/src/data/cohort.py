"""
cohort.py
---------
Defines the MCI cohort and assigns binary labels without using baseline or
post-conversion measurements as predictors.
"""
import logging
from typing import Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
CDR_MCI = 0.5
CDR_AD_THRESHOLD = 1.0
DX_MCI_TO_AD = [5]
DX_MCI_STABLE = [2]
DX_MCI_CODES = [2, 4, 5]


def _empty_labels() -> pd.DataFrame:
    return pd.DataFrame(columns=['RID', 'LABEL', 'N_VISITS',
                                 'CONVERSION_MONTH', 'FOLLOWUP_MONTHS',
                                 'LANDMARK_MONTH'])


def _label_by_cdr(df: pd.DataFrame, require_followup_months: int = 6,
                  landmark_month: Optional[int] = None) -> pd.DataFrame:
    """Label baseline CDR=0.5 participants from follow-up CDR values."""
    logger.info('Labeling cohort using CDR global scores (no DXSUM available).')
    df = df.sort_values(['RID', 'VISIT_MONTH']).copy()
    # groupby.first() is unsafe here: it takes the first non-null value per
    # column and can combine baseline and future rows.
    baseline = (df.drop_duplicates('RID', keep='first')
                  [['RID', 'CDGLOBAL', 'VISIT_MONTH']]
                  .rename(columns={'CDGLOBAL': 'CDGLOBAL_BL',
                                   'VISIT_MONTH': 'BL_MONTH'}))
    mci_rids = baseline.loc[baseline['CDGLOBAL_BL'] == CDR_MCI, 'RID'].unique()
    df_mci = df[df['RID'].isin(mci_rids)].copy()
    results = []
    for rid, group in df_mci.groupby('RID'):
        group = group.sort_values('VISIT_MONTH')
        bl_month = group['VISIT_MONTH'].iloc[0]
        if pd.isna(bl_month) or len(group) < 2:
            continue

        if landmark_month is not None:
            cutoff_month = bl_month + landmark_month
            obs_fu = group[(group['VISIT_MONTH'] > bl_month) &
                           (group['VISIT_MONTH'] <= cutoff_month)]['CDGLOBAL'].dropna()
            if (obs_fu >= CDR_AD_THRESHOLD).any():
                # Already converted during the landmark observation window
                continue
            follow_ups = group[group['VISIT_MONTH'] > cutoff_month]
            ref_month = cutoff_month
        else:
            cutoff_month = np.nan
            follow_ups = group[group['VISIT_MONTH'] > bl_month]
            ref_month = bl_month

        if follow_ups.empty:
            continue
        followup_months = follow_ups['VISIT_MONTH'].max() - ref_month
        if pd.notna(followup_months) and followup_months < require_followup_months:
            continue
        fu_cdr = follow_ups['CDGLOBAL'].dropna()
        if fu_cdr.empty:
            continue
        converted = int((fu_cdr >= CDR_AD_THRESHOLD).any())
        conversion_month = (follow_ups.loc[fu_cdr.index[fu_cdr >= CDR_AD_THRESHOLD],
                                            'VISIT_MONTH'].min()
                            if converted else np.nan)
        results.append({'RID': rid, 'LABEL': converted, 'N_VISITS': len(group),
                        'CONVERSION_MONTH': conversion_month,
                        'FOLLOWUP_MONTHS': followup_months,
                        'LANDMARK_MONTH': cutoff_month})
    labels_df = pd.DataFrame(results) if results else _empty_labels()
    logger.info('Cohort: %d participants | %d converters | %d stable MCI',
                len(labels_df), int(labels_df['LABEL'].sum()) if len(labels_df) else 0,
                int((labels_df['LABEL'] == 0).sum()) if len(labels_df) else 0)
    return labels_df


def _label_by_dxsum(dx_df: pd.DataFrame, merged_df: pd.DataFrame,
                    require_followup_months: int = 6,
                    landmark_month: Optional[int] = None) -> pd.DataFrame:
    """Label baseline-MCI participants from DXSUM follow-up diagnoses."""
    logger.info('Labeling cohort using DXSUM.')
    dx_df = dx_df.sort_values(['RID', 'VISIT_MONTH']).copy()
    dx_col = next((c for c in ['DXCHANGE', 'DIAGNOSIS', 'DX'] if c in dx_df), None)
    if dx_col is None:
        logger.warning('DXSUM has no diagnosis column; falling back to CDR.')
        return _label_by_cdr(merged_df, require_followup_months, landmark_month)
    dx_df[dx_col] = pd.to_numeric(dx_df[dx_col], errors='coerce')
    baseline = dx_df.drop_duplicates('RID', keep='first')
    mci_rids = baseline.loc[baseline[dx_col].isin(DX_MCI_CODES), 'RID'].unique()
    dx_mci = dx_df[dx_df['RID'].isin(mci_rids)]
    results = []
    for rid, group in dx_mci.groupby('RID'):
        group = group.sort_values('VISIT_MONTH')
        bl_month = group['VISIT_MONTH'].iloc[0]
        n_visits = int((merged_df['RID'] == rid).sum())
        if pd.isna(bl_month) or n_visits < 2:
            continue

        if landmark_month is not None:
            cutoff_month = bl_month + landmark_month
            obs_fu = group[(group['VISIT_MONTH'] > bl_month) &
                           (group['VISIT_MONTH'] <= cutoff_month)][dx_col].dropna()
            if obs_fu.isin([5, 6]).any():
                continue
            follow_ups = group[group['VISIT_MONTH'] > cutoff_month]
            ref_month = cutoff_month
        else:
            cutoff_month = np.nan
            follow_ups = group[group['VISIT_MONTH'] > bl_month]
            ref_month = bl_month

        if follow_ups.empty:
            continue
        followup_months = follow_ups['VISIT_MONTH'].max() - ref_month
        if pd.notna(followup_months) and followup_months < require_followup_months:
            continue
        fu_dx = follow_ups[dx_col].dropna()
        if fu_dx.empty:
            continue
        converted = int(fu_dx.isin([5, 6]).any())
        conversion_month = (follow_ups.loc[fu_dx.index[fu_dx.isin([5, 6])],
                                            'VISIT_MONTH'].min()
                            if converted else np.nan)
        results.append({'RID': rid, 'LABEL': converted, 'N_VISITS': n_visits,
                        'CONVERSION_MONTH': conversion_month,
                        'FOLLOWUP_MONTHS': followup_months,
                        'LANDMARK_MONTH': cutoff_month})
    return pd.DataFrame(results) if results else _empty_labels()


def define_cohort(merged_df: pd.DataFrame, dxsum_df: pd.DataFrame | None = None,
                  min_visits: int = 2,
                  require_followup_months: int = 6,
                  landmark_month: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return participant labels and labeled longitudinal rows."""
    if dxsum_df is not None:
        labels_df = _label_by_dxsum(dxsum_df, merged_df, require_followup_months, landmark_month)
    else:
        labels_df = _label_by_cdr(merged_df, require_followup_months, landmark_month)
    if min_visits > 2 and len(labels_df):
        labels_df = labels_df[labels_df['N_VISITS'] >= min_visits].copy()
    labeled_rids = labels_df['RID'].tolist()
    long_df = merged_df[merged_df['RID'].isin(labeled_rids)].copy()
    long_df = long_df.merge(labels_df[['RID', 'LABEL']], on='RID', how='left')
    logger.info('Final cohort: %d participants, %d visit-rows', len(labels_df), len(long_df))
    return labels_df, long_df
