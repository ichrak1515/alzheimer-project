"""
train_mri.py
------------
Train and evaluate a 2D MRI CNN model on ``data/archive/Alzheimers disease MRI images``
using strict subject-level StratifiedGroupKFold cross-validation so slices from
the same subject never cross train/test boundaries.

Usage:
  python scripts/train_mri.py --config config.yaml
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
import yaml
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.mri_dataset import discover_mri_samples
from src.models.mri_model import MRIClassifier
from src.evaluation.metrics import (
    compute_metrics, bootstrap_ci, get_roc_curve, get_pr_curve,
)
from src.evaluation.visualizations import (
    plot_roc_curves, plot_pr_curves, plot_confusion_matrix, plot_training_curves,
)
from src.ops.tracking import (
    start_run, log_config, log_metrics, log_ci_metrics,
    log_training_history, log_artifact, log_pytorch_model, end_run,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s – %(message)s',
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger('train_mri')


def parse_args():
    p = argparse.ArgumentParser(description='Train 2D MRI CNN model (AD vs MCI)')
    p.add_argument('--config', default='config.yaml')
    p.add_argument('--mri-dir', default=None)
    p.add_argument('--results-dir', default=None)
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    mri_cfg = cfg.get('mri', {})
    seed = cfg.get('seed', 42)
    np.random.seed(seed)

    mri_dir = args.mri_dir or mri_cfg.get('data_dir', 'data/archive/Alzheimers disease MRI images')
    results_dir = args.results_dir or cfg['data']['results_dir']
    figures_dir = os.path.join(results_dir, 'figures')
    models_dir = os.path.join(results_dir, 'models')
    preds_dir = os.path.join(results_dir, 'predictions')
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)

    classes = tuple(mri_cfg.get('classes', ['MCI', 'AD']))
    df = discover_mri_samples(mri_dir, classes=classes)

    start_run(
        'ADNI_RQ3',
        'MRI_CNN',
        tags={
            'model_name': 'MRI_CNN',
            'model_family': 'cnn_2d',
            'modality': 'mri_dicom_2d',
            'cohort': 'external_archive_20subj',
        },
    )
    log_config(mri_cfg, prefix='model')
    log_config({
        'n_subjects': int(df['subject_id'].nunique()),
        'n_slices': int(len(df)),
        'classes': list(classes),
    }, prefix='dataset')

    n_subjects = df['subject_id'].nunique()
    n_splits = min(mri_cfg.get('n_splits', 5), n_subjects)
    sgkf = StratifiedGroupKFold(n_splits=n_splits)

    oof_probs = np.zeros(len(df), dtype=float)
    last_train_losses, last_val_losses = [], []
    shared_cache = {}

    for fold, (tr_idx, te_idx) in enumerate(
        sgkf.split(df['path'].values, df['label'].values, groups=df['subject_id'].values),
        start=1,
    ):
        tr_subjs = set(df.iloc[tr_idx]['subject_id'])
        te_subjs = set(df.iloc[te_idx]['subject_id'])
        assert not (tr_subjs & te_subjs), 'Subject leakage detected in MRI fold!'

        logger.info(
            f'MRI Fold {fold}/{n_splits}: train={len(tr_idx)} slices ({len(tr_subjs)} subj) | '
            f'test={len(te_idx)} slices ({len(te_subjs)} subj)'
        )
        model = MRIClassifier(
            img_size=mri_cfg.get('img_size', 128),
            batch_size=mri_cfg.get('batch_size', 16),
            epochs=mri_cfg.get('epochs', 35),
            patience=mri_cfg.get('patience', 10),
            lr=mri_cfg.get('lr', 1e-3),
            random_state=seed + fold,
            slice_cache=shared_cache,
        )
        model.fit(
            df.iloc[tr_idx]['path'].values,
            df.iloc[tr_idx]['label'].values,
            df.iloc[te_idx]['path'].values,
            df.iloc[te_idx]['label'].values,
        )
        oof_probs[te_idx] = model.predict_proba(df.iloc[te_idx]['path'].values)
        last_train_losses = model.train_losses_
        last_val_losses = model.val_losses_

    df['oof_prob'] = oof_probs

    # Subject-level aggregation (mean slice probability per patient)
    subj_df = (
        df.groupby('subject_id', as_index=False)
          .agg(label=('label', 'first'), prob=('oof_prob', 'mean'))
    )
    y_subj = subj_df['label'].values.astype(int)
    p_subj = subj_df['prob'].values.astype(float)
    pred_subj = (p_subj >= 0.5).astype(int)

    # Slice-level metrics too (for transparency)
    y_slice = df['label'].values.astype(int)
    p_slice = df['oof_prob'].values.astype(float)
    slice_metrics = compute_metrics(y_slice, (p_slice >= 0.5).astype(int), p_slice)

    metrics = compute_metrics(y_subj, pred_subj, p_subj)
    ci = bootstrap_ci(
        y_subj, p_subj,
        n_iterations=cfg['evaluation']['bootstrap_iterations'],
        random_state=seed,
    )

    logger.info(
        f'MRI_CNN (Subject-level OOF, N={len(subj_df)}): '
        f'AUC={metrics["roc_auc"]:.3f} | AP={metrics["average_precision"]:.3f} | '
        f'BalAcc={metrics["balanced_accuracy"]:.3f} | '
        f'Sens={metrics["sensitivity"]:.3f} | Spec={metrics["specificity"]:.3f}'
    )
    logger.info(
        f'MRI_CNN (Slice-level OOF, N={len(df)}): '
        f'AUC={slice_metrics["roc_auc"]:.3f} | BalAcc={slice_metrics["balanced_accuracy"]:.3f}'
    )

    # Save predictions and figures
    np.savez(os.path.join(preds_dir, 'MRI_CNN.npz'), y_true=y_subj, y_prob=p_subj)

    fpr, tpr, _ = get_roc_curve(y_subj, p_subj)
    prec, recall, _ = get_pr_curve(y_subj, p_subj)
    plot_roc_curves(
        {'MRI_CNN': {'fpr': fpr, 'tpr': tpr, 'auc': metrics['roc_auc']}},
        os.path.join(figures_dir, 'roc_MRI_CNN.png'),
        title='ROC – MRI_CNN (Subject-Level OOF, AD vs MCI)',
    )
    plot_pr_curves(
        {'MRI_CNN': {'precision': prec, 'recall': recall, 'ap': metrics['average_precision']}},
        os.path.join(figures_dir, 'pr_MRI_CNN.png'),
        baseline_rate=float(y_subj.mean()),
        title='PR – MRI_CNN (Subject-Level OOF, AD vs MCI)',
    )
    cm = confusion_matrix(y_subj, pred_subj, labels=[0, 1])
    plot_confusion_matrix(
        cm, 'MRI_CNN', os.path.join(figures_dir, 'cm_MRI_CNN.png'),
        labels=list(classes),
    )
    if last_train_losses:
        plot_training_curves(
            last_train_losses, last_val_losses, 'MRI_CNN',
            os.path.join(figures_dir, 'loss_MRI_CNN.png'),
        )

    # Fit final deployable checkpoint on all MRI slices
    final_model = MRIClassifier(
        img_size=mri_cfg.get('img_size', 128),
        batch_size=mri_cfg.get('batch_size', 16),
        epochs=max(10, int(mri_cfg.get('epochs', 35) * 0.7)),
        patience=mri_cfg.get('patience', 10),
        lr=mri_cfg.get('lr', 1e-3),
        random_state=seed,
        slice_cache=shared_cache,
    )
    final_model.fit(df['path'].values, df['label'].values)
    ckpt_path = os.path.join(models_dir, 'MRI_CNN.pt')
    final_model.save(ckpt_path)

    out = {
        'MRI_CNN': {
            **{k: (float(v) if isinstance(v, (np.floating, float)) else int(v))
               for k, v in metrics.items()},
            'ci': ci,
            'n_subjects': int(len(subj_df)),
            'n_slices': int(len(df)),
            'slice_roc_auc': float(slice_metrics['roc_auc']),
        }
    }
    mri_json = os.path.join(results_dir, 'mri_results.json')
    with open(mri_json, 'w') as f:
        json.dump(out, f, indent=2)

    mri_csv = os.path.join(results_dir, 'mri_metrics.csv')
    pd.DataFrame([{
        'model': 'MRI_CNN',
        **{k: v for k, v in metrics.items() if k not in ('tp', 'fp', 'tn', 'fn')},
    }]).to_csv(mri_csv, index=False)

    log_metrics(metrics)
    log_ci_metrics(ci)
    log_metrics({'slice_roc_auc': slice_metrics['roc_auc']})
    log_training_history(last_train_losses, last_val_losses)
    for fig_name in ('roc_MRI_CNN.png', 'pr_MRI_CNN.png', 'cm_MRI_CNN.png', 'loss_MRI_CNN.png'):
        log_artifact(os.path.join(figures_dir, fig_name), artifact_path='figures')
    log_artifact(mri_json, artifact_path='reports')
    log_artifact(mri_csv, artifact_path='reports')
    log_artifact(os.path.join(preds_dir, 'MRI_CNN.npz'), artifact_path='predictions')
    log_artifact(ckpt_path, artifact_path='models')
    log_pytorch_model(getattr(final_model, 'net_', None), name='mlflow_model')
    end_run()
    logger.info('=== MRI CNN training complete ===')
    return out


if __name__ == '__main__':
    main()
