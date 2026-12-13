"""Local MLflow tracking helpers for reproducible ADNI RQ3 experiments."""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)


def get_tracking_uri(tracking_dir: str = "mlruns") -> tuple[str, Path]:
    """Return the SQLite tracking URI and resolved artifact directory."""
    artifact_dir = Path(tracking_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    db_path = artifact_dir.parent / "mlflow.db"
    return f"sqlite:///{db_path.as_posix()}", artifact_dir


def ensure_experiment(experiment_name: str, tracking_dir: str = "mlruns") -> str:
    """Configure tracking URI and create/return the experiment ID."""
    tracking_uri, artifact_dir = get_tracking_uri(tracking_dir)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(
            experiment_name, artifact_location=artifact_dir.as_uri()
        )
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_name)
    return experiment_id


def start_run(
    experiment_name: str,
    run_name: str,
    tracking_dir: str = "mlruns",
    nested: bool = False,
    tags: Optional[Mapping[str, Any]] = None,
):
    """Start a local MLflow run using the SQLite backend.

    If ``MLFLOW_PARENT_RUN_ID`` is set in the environment and no run is
    currently active in this process, attaches as a nested child run under that
    parent pipeline run.
    """
    experiment_id = ensure_experiment(experiment_name, tracking_dir)
    parent_run_id = os.environ.get("MLFLOW_PARENT_RUN_ID")
    clean_tags = {str(k): str(v) for k, v in (tags or {}).items() if v is not None}

    if parent_run_id and mlflow.active_run() is None:
        clean_tags.setdefault("mlflow.parentRunId", parent_run_id)
        nested = True

    return mlflow.start_run(
        run_name=run_name,
        experiment_id=experiment_id,
        nested=nested,
        tags=clean_tags or None,
    )


def _flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(_flatten(value, name))
        elif isinstance(value, (list, tuple)):
            flat[name[:250]] = ",".join(str(x) for x in value)[:250]
        elif isinstance(value, (str, int, float, bool)):
            flat[name[:250]] = value
    return flat


def log_config(config: Mapping[str, Any], prefix: str = "") -> None:
    """Log scalar/list configuration values as MLflow parameters."""
    params = _flatten(config, prefix=prefix)
    if params:
        mlflow.log_params({k: str(v)[:500] for k, v in params.items()})


def log_tags(tags: Mapping[str, Any]) -> None:
    """Log non-empty tags on the active MLflow run."""
    clean = {str(k): str(v) for k, v in tags.items() if v is not None}
    if clean:
        mlflow.set_tags(clean)


def log_metrics(metrics: Mapping[str, Any], prefix: str = "", step: Optional[int] = None) -> None:
    """Log finite numeric metrics (unified names when ``prefix=''``)."""
    clean: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) or hasattr(value, "__float__"):
            try:
                fval = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fval):
                name = f"{prefix}.{key}" if prefix else str(key)
                clean[name[:250]] = fval
    if clean:
        mlflow.log_metrics(clean, step=step)


def log_ci_metrics(ci: Mapping[str, Mapping[str, Any]], metrics_keys: Sequence[str] = ("roc_auc", "average_precision", "balanced_accuracy", "f1")) -> None:
    """Log bootstrap 95% CI lower/upper bounds for key metrics."""
    bounds: dict[str, float] = {}
    for m in metrics_keys:
        entry = ci.get(m)
        if not isinstance(entry, Mapping):
            continue
        for src_key, suffix in (("ci_lower", "ci_lo"), ("ci_upper", "ci_hi")):
            val = entry.get(src_key)
            if val is not None and math.isfinite(float(val)):
                bounds[f"{m}_{suffix}"] = float(val)
    if bounds:
        mlflow.log_metrics(bounds)


def log_training_history(
    train_losses: Optional[Sequence[float]],
    val_losses: Optional[Sequence[float]] = None,
) -> None:
    """Log epoch-by-epoch train/val loss curves for interactive MLflow charts."""
    if not train_losses:
        return
    for idx, t_loss in enumerate(train_losses, start=1):
        step_metrics: dict[str, float] = {}
        if t_loss is not None and math.isfinite(float(t_loss)):
            step_metrics["train_loss"] = float(t_loss)
        if val_losses and idx - 1 < len(val_losses):
            v_loss = val_losses[idx - 1]
            if v_loss is not None and math.isfinite(float(v_loss)):
                step_metrics["val_loss"] = float(v_loss)
        if step_metrics:
            mlflow.log_metrics(step_metrics, step=idx)


def log_artifact(path: str | Path, artifact_path: Optional[str] = None) -> None:
    """Log a file when it exists; missing optional artifacts are skipped."""
    p = Path(path)
    if p.exists() and p.is_file():
        mlflow.log_artifact(str(p), artifact_path=artifact_path)


def log_sklearn_model(estimator: Any, name: str = "model") -> None:
    """Log a scikit-learn estimator cleanly using MLflow's sklearn flavor."""
    try:
        mlflow.sklearn.log_model(estimator, name=name, pip_requirements=["scikit-learn"])
    except Exception as exc:
        logger.debug("Skipping native sklearn log_model: %s", exc)


def log_pytorch_model(module: Any, name: str = "model") -> None:
    """Log a PyTorch nn.Module cleanly using MLflow's pytorch flavor."""
    if module is None:
        return
    try:
        mlflow.pytorch.log_model(module, name=name, pip_requirements=["torch"])
    except Exception as exc:
        logger.debug("Skipping native pytorch log_model: %s", exc)


def end_run() -> None:
    """Close the active run if one exists."""
    while mlflow.active_run() is not None:
        mlflow.end_run()
