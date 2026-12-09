"""Experiment tracking with MLflow (SQLite store mlflow.db; `mlflow ui --backend-store-uri sqlite:///mlflow.db`).

Every pipeline / backtest / benchmark run logs its parameters, a flattened view of its metrics and
its report files, so results are comparable across code versions.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


def flatten(d: dict, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key.replace(" ", "_")[:250]] = float(v)
    return out


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def log_run(name: str, params: dict[str, Any], metrics: dict, artifacts: list[str | Path] = ()) -> None:
    try:
        import mlflow
    except ImportError:  # tracking is optional
        return
    try:
        _log(mlflow, name, params, metrics, artifacts)
    except Exception as e:  # tracking must never break the nightly run
        print(f"[tracking] mlflow logging failed: {e!r}", flush=True)


def _log(mlflow, name, params, metrics, artifacts) -> None:
    mlflow.set_tracking_uri(f"sqlite:///{Path('mlflow.db').resolve()}")
    mlflow.set_experiment("freshcast")
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("git_sha", git_sha())
        mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        flat = flatten(metrics)
        for i in range(0, len(flat), 900):  # mlflow caps metrics per call
            mlflow.log_metrics(dict(list(flat.items())[i : i + 900]))
        for a in artifacts:
            if Path(a).exists():
                mlflow.log_artifact(str(a))
