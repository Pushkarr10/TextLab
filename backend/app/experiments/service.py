"""Experiment Manager with environment & artifact hashing metadata."""
from __future__ import annotations

import importlib.metadata
import json
import platform
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any

from backend.app.core.database import Database
from backend.app.core.security import resolve_within, sha256_file
from backend.app.datasets.service import DatasetService
from backend.app.models.schemas import ExperimentCreate, ExperimentOut
from backend.app.services.project_service import ProjectService


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def capture_environment_snapshot() -> dict[str, Any]:
    pkgs = ["pandas", "numpy", "scikit-learn", "nltk", "matplotlib", "plotly", "ipython", "ipykernel", "jupyter_client"]
    installed = {}
    for pkg in pkgs:
        try:
            installed[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": installed,
    }


class ExperimentService:
    def __init__(
        self,
        db: Database,
        project_service: ProjectService,
        dataset_service: DatasetService,
    ) -> None:
        self.db = db
        self.projects = project_service
        self.datasets = dataset_service

    def _row_to_model(self, row: sqlite3.Row) -> ExperimentOut:
        return ExperimentOut(
            id=row["id"],
            project_id=row["project_id"],
            name=row["name"],
            description=row["description"],
            dataset_id=row["dataset_id"],
            script_path=row["script_path"],
            status=row["status"],
            duration_ms=float(row["duration_ms"] or 0.0),
            stdout=row["stdout"],
            stderr=row["stderr"],
            error_text=row["error_text"],
            metrics=json.loads(row["metrics_json"] or "{}"),
            artifacts=json.loads(row["artifacts_json"] or "[]"),
            env=json.loads(row["env_json"] or "{}"),
            dataset_sha256=row["dataset_sha256"],
            script_sha256=row["script_sha256"],
            executed_at=row["executed_at"],
            created_at=row["created_at"],
        )

    def create_experiment(self, project_id: str, payload: ExperimentCreate) -> ExperimentOut:
        root = self.projects.project_root(project_id)
        exp_id = uuid.uuid4().hex[:12]
        now = _utc_now()

        dataset_sha = ""
        if payload.dataset_id:
            ds = self.datasets.get_dataset(payload.dataset_id)
            if ds and ds.project_id == project_id:
                dataset_sha = ds.sha256

        script_sha = ""
        if payload.script_path:
            try:
                sp = resolve_within(root, payload.script_path)
                if sp.exists() and sp.is_file():
                    script_sha = sha256_file(sp)
            except Exception:
                script_sha = ""

        env = capture_environment_snapshot()

        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    id, project_id, name, description, dataset_id, script_path,
                    status, duration_ms, stdout, stderr, error_text,
                    metrics_json, artifacts_json, env_json,
                    dataset_sha256, script_sha256, executed_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    project_id,
                    payload.name.strip(),
                    payload.description.strip(),
                    payload.dataset_id,
                    payload.script_path,
                    payload.status,
                    float(payload.duration_ms),
                    payload.stdout,
                    payload.stderr,
                    payload.error_text,
                    json.dumps(payload.metrics),
                    json.dumps(payload.artifacts),
                    json.dumps(env),
                    dataset_sha,
                    script_sha,
                    now if payload.status in ("completed", "failed") else None,
                    now,
                ),
            )

        # Save portable JSON snapshot inside project's experiments/ folder
        exp_out = self.get_experiment(exp_id)
        assert exp_out is not None
        snap_dir = root / "experiments"
        snap_dir.mkdir(parents=True, exist_ok=True)
        (snap_dir / f"{exp_id}.json").write_text(
            exp_out.model_dump_json(indent=2), encoding="utf-8"
        )
        return exp_out

    def list_experiments(self, project_id: str) -> list[ExperimentOut]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
        return [self._row_to_model(r) for r in rows]

    def get_experiment(self, experiment_id: str) -> ExperimentOut | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
        return self._row_to_model(row) if row else None

    def delete_experiment(self, experiment_id: str) -> bool:
        exp = self.get_experiment(experiment_id)
        if exp is None:
            return False
        root = self.projects.project_root(exp.project_id)
        with self.db.connection() as conn:
            conn.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
        snap = root / "experiments" / f"{experiment_id}.json"
        if snap.exists():
            snap.unlink(missing_ok=True)
        return True
