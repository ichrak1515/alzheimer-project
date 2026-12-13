import numpy as np
import pandas as pd

from src.data.cohort import define_cohort
from src.data.loader import load_cdr, _compute_mmse_total
from src.data.preprocessing import build_baseline_features, build_sequence_features


def _rows():
    return pd.DataFrame([
        {'RID': 1, 'VISIT_MONTH': 0, 'CDGLOBAL': 0.5, 'CDRSB': 1.0,
         'MMSE_TOTAL': np.nan},
        {'RID': 1, 'VISIT_MONTH': 6, 'CDGLOBAL': 1.0, 'CDRSB': 4.0,
         'MMSE_TOTAL': 20.0},
        {'RID': 1, 'VISIT_MONTH': 12, 'CDGLOBAL': 2.0, 'CDRSB': 6.0,
         'MMSE_TOTAL': 18.0},
        {'RID': 2, 'VISIT_MONTH': 0, 'CDGLOBAL': 0.5, 'CDRSB': 1.5,
         'MMSE_TOTAL': 26.0},
        {'RID': 2, 'VISIT_MONTH': 3, 'CDGLOBAL': 0.5, 'CDRSB': 1.5,
         'MMSE_TOTAL': 25.0},
    ])


def test_baseline_does_not_backfill_from_future_visit():
    df = _rows()
    labels, long_df = define_cohort(df, require_followup_months=3)
    X, _ = build_baseline_features(long_df, labels, ['CDGLOBAL', 'MMSE_TOTAL'])
    assert np.isnan(X.loc[1, 'MMSE_TOTAL'])


def test_followup_requirement_is_enforced():
    labels, _ = define_cohort(_rows(), require_followup_months=6)
    assert set(labels['RID']) == {1}


def test_sequence_excludes_conversion_and_post_conversion_visits():
    df = _rows()
    labels, long_df = define_cohort(df, require_followup_months=3)
    X, masks, _, rids = build_sequence_features(
        long_df, labels, ['CDGLOBAL'], max_seq_len=5
    )
    assert rids == [1, 2]
    assert masks.sum(axis=1).tolist() == [1.0, 2.0]
    assert X[0, 0, 0] == 0.5


def test_load_cdr_replaces_negative_sentinel_with_nan(tmp_path):
    csv_path = tmp_path / 'CDR_test.csv'
    pd.DataFrame([
        {'RID': 10, 'VISCODE2': 'sc', 'CDGLOBAL': 0.5, 'CDRSB': -1, 'CDMEMORY': 0.5},
        {'RID': 10, 'VISCODE2': 'm12', 'CDGLOBAL': -1, 'CDRSB': 2.0, 'CDMEMORY': -1},
    ]).to_csv(csv_path, index=False)
    df = load_cdr(str(csv_path))
    assert df['VISCODE_NORM'].iloc[0] == 'bl'
    assert np.isnan(df.loc[df['VISCODE_NORM'] == 'bl', 'CDRSB'].iloc[0])
    assert np.isnan(df.loc[df['VISCODE_NORM'] == 'm12', 'CDGLOBAL'].iloc[0])


def test_compute_mmse_excludes_not_attempted_flag():
    item_df = pd.DataFrame([{
        'MMSE_QUESTIONNAIRENOTATTEMPTED': 1,
        **{f'MMSE_Q{i}': 1 for i in range(1, 11)},
    }])
    total = _compute_mmse_total(item_df)
    assert total.iloc[0] == 10


def test_landmark_equalizes_observation_window():
    df = pd.DataFrame([
        # RID 1 converts at m24 (after landmark 12) -> kept, sequence capped at <=12 (2 visits)
        {'RID': 1, 'VISIT_MONTH': 0, 'CDGLOBAL': 0.5, 'CDRSB': 1.0},
        {'RID': 1, 'VISIT_MONTH': 12, 'CDGLOBAL': 0.5, 'CDRSB': 1.5},
        {'RID': 1, 'VISIT_MONTH': 24, 'CDGLOBAL': 1.0, 'CDRSB': 4.0},
        # RID 2 converts at m06 (within landmark 12) -> excluded
        {'RID': 2, 'VISIT_MONTH': 0, 'CDGLOBAL': 0.5, 'CDRSB': 1.0},
        {'RID': 2, 'VISIT_MONTH': 6, 'CDGLOBAL': 1.0, 'CDRSB': 4.0},
        {'RID': 2, 'VISIT_MONTH': 24, 'CDGLOBAL': 1.0, 'CDRSB': 5.0},
        # RID 3 stable through m36 -> kept, sequence capped at <=12 (2 visits)
        {'RID': 3, 'VISIT_MONTH': 0, 'CDGLOBAL': 0.5, 'CDRSB': 1.0},
        {'RID': 3, 'VISIT_MONTH': 12, 'CDGLOBAL': 0.5, 'CDRSB': 1.0},
        {'RID': 3, 'VISIT_MONTH': 36, 'CDGLOBAL': 0.5, 'CDRSB': 1.5},
    ])
    labels, long_df = define_cohort(df, require_followup_months=6, landmark_month=12)
    assert set(labels['RID']) == {1, 3}
    _, masks, _, rids = build_sequence_features(
        long_df, labels, ['CDGLOBAL'], max_seq_len=5, landmark_month=12
    )
    assert rids == [1, 3]
    assert masks.sum(axis=1).tolist() == [2.0, 2.0]
