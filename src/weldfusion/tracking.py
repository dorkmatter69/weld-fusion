"""MLflow logging for the evaluation contract (docs/EVALUATION_CONTRACT.md).

One parent run per invocation, one child run per (split protocol, seed).
Logging always happens on the Mac: Modal launchers call this from their local
entrypoint after the remote job returns its aggregate metrics, so no MLflow
server has to be reachable from Modal.

The store defaults to ~/weldops-private/mlflow/mlflow.db (private, never in
Git). Set MLFLOW_TRACKING_URI to use another store. If mlflow is not installed
the helpers print a warning and do nothing, so experiments still run.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

DEFAULT_STORE = Path.home() / "weldops-private" / "mlflow"
REQUIRED_TAGS = ("experiment_id", "compute")


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state(repo=None) -> dict:
    repo = repo or Path(__file__).resolve().parents[2]
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {"git_commit": run("rev-parse", "HEAD") or "unknown",
            "git_dirty": str(bool(run("status", "--porcelain")))}


def _mlflow():
    try:
        import mlflow
    except ImportError:
        print("mlflow not installed: skipping tracking (pip install mlflow-skinny)")
        return None
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        DEFAULT_STORE.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{DEFAULT_STORE / 'mlflow.db'}")
    return mlflow


@contextmanager
def experiment_run(experiment_id: str, run_name: str, *, compute: str,
                   manifest=None, params: dict | None = None, command: str = ""):
    """Parent run. `experiment_id` is a roadmap ID such as "E00"; `compute` is "mac" or "modal"."""
    mlflow = _mlflow()
    if mlflow is None:
        yield None
        return
    mlflow.set_experiment(f"weldops/{experiment_id}")
    tags = {"experiment_id": experiment_id, "compute": compute, "command": command,
            **git_state()}
    if manifest:
        tags["manifest_sha256"] = sha256(manifest)
    with mlflow.start_run(run_name=run_name, tags=tags):
        if params:
            mlflow.log_params(params)
        yield mlflow


def log_split(mlflow, protocol: str, seed: int, metrics: dict, params: dict | None = None):
    """Child run for one split protocol ("paper" or "session") and seed. Aggregates only."""
    if mlflow is None:
        return
    if protocol not in ("paper", "session"):
        raise ValueError(f"unknown protocol {protocol!r}")
    with mlflow.start_run(run_name=f"{protocol}-seed{seed}", nested=True,
                          tags={"protocol": protocol, "seed": str(seed)}):
        mlflow.log_params({"protocol": protocol, "seed": seed, **(params or {})})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})


def log_summary(mlflow, protocol: str, runs: list[dict]):
    """Mean and std across seeds on the parent run, e.g. session/test_auc_mean."""
    if mlflow is None or not runs:
        return
    import statistics
    for key in runs[0]:
        values = [float(r[key]) for r in runs]
        mlflow.log_metric(f"{protocol}/{key}_mean", statistics.fmean(values))
        mlflow.log_metric(f"{protocol}/{key}_std", statistics.pstdev(values))
