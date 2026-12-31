"""Project Manager: SQLite CRUD + predictable per-project directory provisioning."""
from __future__ import annotations

import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.core.database import Database
from backend.app.core.security import slugify
from backend.app.models.schemas import ProjectCreate, ProjectOut

PROJECT_SUBDIRS = (
    "data/raw",
    "data/processed",
    "data/filtered",
    "notebooks",
    "scripts",
    "outputs/plots",
    "outputs/reports",
    "experiments",
    "metadata",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ProjectService:
    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db

    def project_root(self, project_id: str) -> Path:
        proj = self.get_project(project_id)
        if proj is None:
            raise KeyError(f"Project not found: {project_id}")
        return (self.settings.projects_dir / proj.slug).resolve()

    def _row_to_model(self, row: sqlite3.Row) -> ProjectOut:
        return ProjectOut(
            id=row["id"],
            name=row["name"],
            slug=row["slug"],
            description=row["description"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_projects(self) -> list[ProjectOut]:
        with self.db.connection() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY created_at DESC").fetchall()
        return [self._row_to_model(r) for r in rows]

    def get_project(self, project_id: str) -> ProjectOut | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return self._row_to_model(row) if row else None

    def get_project_by_name(self, name: str) -> ProjectOut | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM projects WHERE lower(name) = lower(?)",
                (name.strip(),),
            ).fetchone()
        return self._row_to_model(row) if row else None

    def create_project(self, payload: ProjectCreate) -> ProjectOut:
        name = payload.name.strip()
        if not name:
            raise ValueError("Project name cannot be empty.")

        base_slug = slugify(name, fallback="project")
        slug = base_slug
        with self.db.connection() as conn:
            existing_name = conn.execute(
                "SELECT id FROM projects WHERE lower(name) = lower(?)", (name,)
            ).fetchone()
            if existing_name:
                raise ValueError(f"A project named '{name}' already exists.")

            suffix = 2
            while (
                conn.execute("SELECT id FROM projects WHERE slug = ?", (slug,)).fetchone()
                or (self.settings.projects_dir / slug).exists()
            ):
                slug = f"{base_slug}_{suffix}"
                suffix += 1

            now = _utc_now()
            project_id = uuid.uuid4().hex[:12]
            conn.execute(
                """
                INSERT INTO projects (id, name, slug, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (project_id, name, slug, payload.description.strip(), now, now),
            )

        self._provision_directories(slug, name, payload.description.strip())
        created = self.get_project(project_id)
        assert created is not None
        return created

    def _provision_directories(self, slug: str, name: str, description: str) -> Path:
        root = self.settings.projects_dir / slug
        for sub in PROJECT_SUBDIRS:
            (root / sub).mkdir(parents=True, exist_ok=True)
        readme = root / "README.md"
        if not readme.exists():
            readme.write_text(
                f"# {name}\n\n"
                f"{description or 'TextLab local NLP workspace.'}\n\n"
                "## Directory Layout\n\n"
                "- `data/raw/` — untouched original uploads\n"
                "- `data/processed/` — parsed tabular datasets ready for Python\n"
                "- `data/filtered/` — saved filtered subsets\n"
                "- `scripts/` — editable Python NLP scripts\n"
                "- `notebooks/` — optional notebooks\n"
                "- `outputs/plots/` — generated Matplotlib/Plotly figures\n"
                "- `outputs/reports/` — saved summaries and CSV reports\n"
                "- `experiments/` — exported experiment snapshots\n"
                "- `metadata/` — project metadata\n",
                encoding="utf-8",
            )
        return root

    def delete_project(self, project_id: str, remove_files: bool = True) -> bool:
        proj = self.get_project(project_id)
        if proj is None:
            return False
        with self.db.connection() as conn:
            conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        if remove_files:
            root = (self.settings.projects_dir / proj.slug).resolve()
            if root.exists() and root.is_relative_to(self.settings.projects_dir.resolve()):
                shutil.rmtree(root, ignore_errors=True)
        return True
