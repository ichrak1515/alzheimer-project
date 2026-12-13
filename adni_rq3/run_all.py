"""
run_all.py
----------
Convenience script to run the complete RQ3 pipeline in sequence.

Usage:
  python run_all.py
  python run_all.py --config config.yaml --data-dir data/raw
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.ops.tracking import start_run, log_tags, end_run


def run(cmd, cwd=None, env=None):
    print(f'\n{"="*60}')
    print(f'Running: {" ".join(cmd)}')
    print('='*60)
    result = subprocess.run(cmd, cwd=cwd or str(Path(__file__).parent), env=env)
    if result.returncode != 0:
        print(f'ERROR: Command failed with code {result.returncode}')
        sys.exit(result.returncode)


def main():
    p = argparse.ArgumentParser(description='Run full RQ3 pipeline')
    p.add_argument('--config', default='config.yaml')
    p.add_argument('--data-dir', default=None)
    p.add_argument('--results-dir', default='results')
    p.add_argument('--model-type', default='GRU', choices=['GRU', 'LSTM'])
    p.add_argument('--skip-tests', action='store_true')
    args = p.parse_args()

    base_dir = str(Path(__file__).parent)

    # 1. Tests
    if not args.skip_tests:
        run([sys.executable, '-m', 'pytest', 'tests/', '-v', '--tb=short'],
            cwd=base_dir)

    # Start parent MLflow pipeline run so all child model runs group neatly in UI
    child_env = os.environ.copy()
    parent_run = start_run(
        'ADNI_RQ3',
        'ADNI_RQ3_Full_Pipeline',
        tags={'stage': 'orchestrator', 'pipeline': 'full_rq3'},
    )
    child_env['MLFLOW_PARENT_RUN_ID'] = parent_run.info.run_id
    try:
        # 2. Baseline training
        cmd = [sys.executable, 'scripts/train_baseline.py',
               '--config', args.config]
        if args.data_dir:
            cmd += ['--data-dir', args.data_dir]
        if args.results_dir:
            cmd += ['--results-dir', args.results_dir]
        run(cmd, cwd=base_dir, env=child_env)

        # 3. Longitudinal training (GRU & LSTM)
        for mtype in (args.model_type, 'LSTM' if args.model_type == 'GRU' else 'GRU'):
            cmd = [sys.executable, 'scripts/train_longitudinal.py',
                   '--config', args.config,
                   '--model-type', mtype]
            if args.data_dir:
                cmd += ['--data-dir', args.data_dir]
            if args.results_dir:
                cmd += ['--results-dir', args.results_dir]
            run(cmd, cwd=base_dir, env=child_env)

        # 4. MRI CNN training (if MRI archive exists)
        if (Path(base_dir) / 'data' / 'archive' / 'Alzheimers disease MRI images').is_dir():
            cmd = [sys.executable, 'scripts/train_mri.py', '--config', args.config]
            if args.results_dir:
                cmd += ['--results-dir', args.results_dir]
            run(cmd, cwd=base_dir, env=child_env)

        # 5. Compare
        run([sys.executable, 'scripts/compare_models.py',
             '--results-dir', args.results_dir],
            cwd=base_dir, env=child_env)
        log_tags({'pipeline_status': 'success'})
    finally:
        end_run()

    print('\n' + '='*60)
    print('Pipeline complete. Check results/ for outputs.')
    print('='*60)


if __name__ == '__main__':
    main()
