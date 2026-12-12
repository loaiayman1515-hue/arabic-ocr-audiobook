"""Experiment tracking. MLflow when installed and MLFLOW_TRACKING_URI is set; otherwise a local JSON
record with the same content, so a run is never lost. Used by evaluation scripts, never by the API."""

from __future__ import annotations

import contextlib
import json
import platform
import subprocess
import time
import uuid
from importlib import metadata
from pathlib import Path
from typing import Protocol

OCR_EXPERIMENT = "arabic-ocr-evaluation"
TTS_EXPERIMENT = "arabic-tts-evaluation"
_PACKAGES = ("arabic-ocr-audiobook", "torch", "transformers", "pymupdf", "opencv-python-headless", "rapidfuzz", "numpy")


def environment_info() -> dict:
    pkgs = {}
    for p in _PACKAGES:
        with contextlib.suppress(metadata.PackageNotFoundError):
            pkgs[p] = metadata.version(p)
    try:
        commit = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False
            ).stdout.strip()
            or None
        )
    except Exception:
        commit = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": pkgs,
        "git_commit": commit,
    }


class ExperimentTracker(Protocol):
    def log_run(
        self, experiment: str, run_name: str, params: dict, metrics: dict, artifacts: dict[str, Path], tags: dict
    ) -> str: ...


class LocalJsonTracker:
    def __init__(self, root: Path):
        self.root = Path(root)

    def log_run(self, experiment, run_name, params, metrics, artifacts, tags) -> str:
        run_id = uuid.uuid4().hex
        d = self.root / experiment / f"{time.strftime('%Y%m%dT%H%M%S')}_{run_id[:8]}"
        d.mkdir(parents=True, exist_ok=True)
        record = {
            "run_id": run_id,
            "run_name": run_name,
            "experiment": experiment,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "params": params,
            "metrics": metrics,
            "tags": tags,
            "environment": environment_info(),
            "artifacts": {k: str(v) for k, v in artifacts.items()},
        }
        (d / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        return run_id


class MlflowTracker:
    def __init__(self, tracking_uri: str):
        import mlflow

        self.mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)

    def log_run(self, experiment, run_name, params, metrics, artifacts, tags) -> str:
        mlflow = self.mlflow
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, dict | list) else v) for k, v in params.items()}
            )
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, int | float)})
            mlflow.set_tags({**tags, "python": platform.python_version()})
            mlflow.log_dict(environment_info(), "environment.json")
            for name, path in artifacts.items():
                if path.is_dir():
                    mlflow.log_artifacts(str(path), artifact_path=name)
                else:
                    mlflow.log_artifact(str(path), artifact_path=name)
            return run.info.run_id


def get_tracker(tracking_uri: str | None, local_root: Path) -> ExperimentTracker:
    if tracking_uri:
        try:
            return MlflowTracker(tracking_uri)
        except ImportError:
            pass
    return LocalJsonTracker(local_root)
