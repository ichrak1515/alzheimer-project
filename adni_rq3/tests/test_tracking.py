"""Tests for local SQLite MLflow tracking helpers."""
from mlflow.tracking import MlflowClient

from src.ops.tracking import (
    end_run,
    get_tracking_uri,
    log_artifact,
    log_ci_metrics,
    log_config,
    log_metrics,
    log_tags,
    log_training_history,
    start_run,
)


def test_tracking_run_logs_params_metrics_history_and_artifacts(tmp_path):
    tracking_dir = str(tmp_path / "mlruns")
    sample_file = tmp_path / "summary.txt"
    sample_file.write_text("ok", encoding="utf-8")

    with start_run(
        "TEST_EXP",
        "test_model_run",
        tracking_dir=tracking_dir,
        tags={"model_family": "linear", "modality": "tabular_T0"},
    ) as run:
        run_id = run.info.run_id
        log_config({"cohort": {"landmark_month": 12}, "features": ["CDRSB", "TMT_B"]})
        log_tags({"stage": "unit_test"})
        log_metrics({"roc_auc": 0.75, "f1": 0.70, "ignored_nan": float("nan")})
        log_ci_metrics({"roc_auc": {"ci_lower": 0.68, "ci_upper": 0.82}})
        log_training_history([0.9, 0.7], [0.85, 0.72])
        log_artifact(sample_file, artifact_path="reports")
    end_run()

    uri, _ = get_tracking_uri(tracking_dir)
    client = MlflowClient(tracking_uri=uri)
    fetched = client.get_run(run_id)
    assert fetched.info.status == "FINISHED"
    assert fetched.data.params["cohort.landmark_month"] == "12"
    assert fetched.data.params["features"] == "CDRSB,TMT_B"
    assert fetched.data.tags["model_family"] == "linear"
    assert fetched.data.metrics["roc_auc"] == 0.75
    assert fetched.data.metrics["roc_auc_ci_lo"] == 0.68
    assert fetched.data.metrics["train_loss"] == 0.7
    artifacts = [a.path for a in client.list_artifacts(run_id, "reports")]
    assert "reports/summary.txt" in artifacts
