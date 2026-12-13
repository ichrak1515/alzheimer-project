"""
compare_models.py
-----------------
Load saved results from baseline and longitudinal experiments
and produce a combined comparison report and figures.

Usage:
  python scripts/compare_models.py --results-dir results/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import roc_auc_score
from src.evaluation.metrics import get_roc_curve
from src.evaluation.visualizations import plot_metric_comparison, plot_roc_curves, PALETTE
from src.ops.tracking import start_run, log_metrics, log_tags, log_artifact, end_run

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('compare_models')


def parse_args():
    p = argparse.ArgumentParser(description='Compare all RQ3 model results')
    p.add_argument('--results-dir', default='results')
    return p.parse_args()


METRICS_TO_SHOW = ['roc_auc', 'average_precision', 'balanced_accuracy',
                   'sensitivity', 'specificity', 'f1']


def load_results(results_dir: str) -> dict:
    combined = {}
    for fname in ('baseline_results.json', 'longitudinal_results.json', 'mri_results.json'):
        fpath = os.path.join(results_dir, fname)
        if os.path.exists(fpath):
            with open(fpath) as f:
                combined.update(json.load(f))
        else:
            logger.warning(f'{fpath} not found – skipping.')
    return combined


def build_summary_table(results: dict) -> pd.DataFrame:
    rows = []
    for model, data in results.items():
        row = {'model': model}
        ci = data.get('ci', {})
        for m in METRICS_TO_SHOW:
            val = data.get(m, float('nan'))
            ci_m = ci.get(m, {})
            row[m] = round(val, 4)
            row[f'{m}_ci_lo'] = round(ci_m.get('ci_lower', float('nan')), 4)
            row[f'{m}_ci_hi'] = round(ci_m.get('ci_upper', float('nan')), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_combined_roc(results_dir: str, figures_dir: str):
    """Re-draw overlaid ROC curves from saved probability arrays if available."""
    preds_dir = os.path.join(results_dir, 'predictions')
    if not os.path.isdir(preds_dir):
        return
    roc_data = {}
    for npz_path in sorted(Path(preds_dir).glob('*.npz')):
        data = np.load(npz_path)
        y_true = data['y_true']
        y_prob = data['y_prob']
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = get_roc_curve(y_true, y_prob)
        roc_data[npz_path.stem] = {
            'fpr': fpr,
            'tpr': tpr,
            'auc': float(roc_auc_score(y_true, y_prob)),
        }
    if roc_data:
        plot_roc_curves(
            roc_data,
            os.path.join(figures_dir, 'rq3_combined_roc.png'),
            title='Combined ROC Curves – All Models',
        )


def plot_summary_table_figure(df: pd.DataFrame, save_path: str):
    """Plot a coloured table of metrics."""
    fig, ax = plt.subplots(figsize=(14, len(df) * 0.8 + 1.5))
    ax.axis('off')

    display_cols = ['model'] + METRICS_TO_SHOW
    display_df = df[display_cols].copy()
    for m in METRICS_TO_SHOW:
        display_df[m] = display_df[m].apply(lambda x: f'{x:.3f}')

    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc='center',
        loc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # Colour header
    for j in range(len(display_df.columns)):
        table[0, j].set_facecolor('#1976D2')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Colour rows alternately
    for i in range(1, len(display_df) + 1):
        for j in range(len(display_df.columns)):
            table[i, j].set_facecolor('#E3F2FD' if i % 2 == 0 else 'white')

    ax.set_title('RQ3 – All Model Metrics (Test Set)', fontsize=14, pad=20)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f'Saved summary table to {save_path}')


def main():
    args = parse_args()
    results_dir = args.results_dir
    figures_dir = os.path.join(results_dir, 'figures')
    os.makedirs(figures_dir, exist_ok=True)

    results = load_results(results_dir)

    if not results:
        logger.error('No results found. Run train_baseline.py and '
                     'train_longitudinal.py first.')
        sys.exit(1)

    # CI results for comparison plot
    ci_results = {}
    for model, data in results.items():
        ci_results[model] = data.get('ci', {
            m: {'mean': data.get(m, 0), 'ci_lower': 0, 'ci_upper': 1}
            for m in METRICS_TO_SHOW
        })

    # Metric comparison plot
    plot_metric_comparison(
        ci_results,
        metrics=['roc_auc', 'average_precision', 'balanced_accuracy', 'f1'],
        save_path=os.path.join(figures_dir, 'rq3_full_comparison.png'),
        title='RQ3: Baseline vs Longitudinal vs MRI – Test Set (95% CI)',
    )
    plot_combined_roc(results_dir, figures_dir)

    # Summary table
    df = build_summary_table(results)
    summary_csv = os.path.join(results_dir, 'rq3_summary.csv')
    df.to_csv(summary_csv, index=False)
    plot_summary_table_figure(
        df, os.path.join(figures_dir, 'rq3_summary_table.png')
    )

    # Track comparison summary in MLflow
    adni_df = df[df['model'] != 'MRI_CNN']
    best_row = (adni_df.sort_values('roc_auc', ascending=False).iloc[0]
                if not adni_df.empty else df.sort_values('roc_auc', ascending=False).iloc[0])
    with start_run(
        'ADNI_RQ3',
        'RQ3_Model_Comparison',
        tags={
            'stage': 'comparison',
            'best_adni_model': str(best_row['model']),
            'n_models_compared': len(df),
        },
    ):
        log_metrics({
            'roc_auc': float(best_row['roc_auc']),
            'average_precision': float(best_row['average_precision']),
            'balanced_accuracy': float(best_row['balanced_accuracy']),
            'f1': float(best_row['f1']),
            'n_models_compared': float(len(df)),
        })
        log_artifact(summary_csv, artifact_path='reports')
        for fig_name in ('rq3_combined_roc.png', 'rq3_full_comparison.png', 'rq3_summary_table.png'):
            log_artifact(os.path.join(figures_dir, fig_name), artifact_path='figures')
        try:
            import mlflow
            mlflow.log_table(df, artifact_file='reports/rq3_summary_table.json')
        except Exception:
            pass
    end_run()

    # Print to console
    print('\n' + '=' * 70)
    print('RQ3 RESULTS SUMMARY')
    print('=' * 70)
    print(df[['model'] + METRICS_TO_SHOW].to_string(index=False))
    print('=' * 70 + '\n')

    logger.info('Comparison complete.')


if __name__ == '__main__':
    main()
