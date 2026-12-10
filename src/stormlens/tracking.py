"""Optional MLflow logging. Everything also lands in DuckDB and reports/, so MLflow is never required."""
from __future__ import annotations

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def run(enabled: bool, experiment: str, name: str, params: dict):
    if not enabled:
        yield None
        return
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("Install the tracking extra: pip install 'stormlens[tracking]'") from exc
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name) as active:
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        yield active


def log_report(active, report: dict) -> None:
    if active is None:
        return
    import mlflow
    flat = {}
    for k, v in report["overall"].items():
        if isinstance(v, (int, float)) and v is not None:
            flat[k] = float(v)
    mlflow.log_metrics(flat)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "report.json"
        p.write_text(json.dumps(report, indent=1, default=str))
        mlflow.log_artifact(str(p))
