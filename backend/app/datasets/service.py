"""Dataset registration, loading, filtering, and immutable subset creation."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from backend.app.core.database import Database
from backend.app.core.security import resolve_within, sha256_file, slugify
from backend.app.datasets.stats import apply_dataset_filter, compute_dataset_stats
from backend.app.models.schemas import DatasetFilterRequest, DatasetOut, DatasetStats
from backend.app.services.project_service import ProjectService


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DatasetService:
    def __init__(self, db: Database, project_service: ProjectService) -> None:
        self.db = db
        self.projects = project_service

    def _row_to_model(self, row: sqlite3.Row) -> DatasetOut:
        stats_data = json.loads(row["stats_json"] or "{}")
        filter_meta = json.loads(row["filter_meta_json"] or "{}")
        return DatasetOut(
            id=row["id"],
            project_id=row["project_id"],
            name=row["name"],
            original_filename=row["original_filename"],
            source_format=row["source_format"],
            relative_path=row["relative_path"],
            raw_relative_path=row["raw_relative_path"] or "",
            text_field=row["text_field"],
            doc_id_field=row["doc_id_field"],
            num_documents=row["num_documents"],
            stats=DatasetStats(**stats_data),
            sha256=row["sha256"] or "",
            parent_dataset_id=row["parent_dataset_id"],
            filter_meta=filter_meta,
            created_at=row["created_at"],
        )

    def _unique_dataset_name(self, project_id: str, desired_name: str) -> str:
        clean = desired_name.strip() or "dataset"
        with self.db.connection() as conn:
            existing = {
                r["name"].lower()
                for r in conn.execute(
                    "SELECT name FROM datasets WHERE project_id = ?", (project_id,)
                ).fetchall()
            }
        if clean.lower() not in existing:
            return clean
        idx = 2
        while f"{clean}_{idx}".lower() in existing:
            idx += 1
        return f"{clean}_{idx}"

    def _unique_csv_path(self, project_root: Path, subdir: str, base_name: str) -> Path:
        folder = resolve_within(project_root, subdir)
        folder.mkdir(parents=True, exist_ok=True)
        slug = slugify(base_name, "dataset")
        candidate = folder / f"{slug}.csv"
        idx = 2
        while candidate.exists():
            candidate = folder / f"{slug}_{idx}.csv"
            idx += 1
        return candidate

    def register_dataframe(
        self,
        project_id: str,
        name: str,
        df: pd.DataFrame,
        original_filename: str,
        source_format: str,
        text_field: str = "text",
        doc_id_field: str | None = None,
        raw_relative_path: str = "",
        target_subdir: str = "data/processed",
        parent_dataset_id: str | None = None,
        filter_meta: dict[str, Any] | None = None,
    ) -> DatasetOut:
        root = self.projects.project_root(project_id)
        final_name = self._unique_dataset_name(project_id, name)
        csv_path = self._unique_csv_path(root, target_subdir, final_name)

        # Save processed dataset with UTF-8 encoding (original raw files remain untouched)
        df.to_csv(csv_path, index=False, encoding="utf-8")
        rel_path = csv_path.resolve().relative_to(root.resolve()).as_posix()
        digest = sha256_file(csv_path)

        stats = compute_dataset_stats(df, text_col="text")
        dataset_id = uuid.uuid4().hex[:12]
        now = _utc_now()

        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    id, project_id, name, original_filename, source_format,
                    relative_path, raw_relative_path, text_field, doc_id_field,
                    num_documents, stats_json, sha256, parent_dataset_id,
                    filter_meta_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    project_id,
                    final_name,
                    original_filename,
                    source_format,
                    rel_path,
                    raw_relative_path,
                    text_field,
                    doc_id_field,
                    int(len(df)),
                    json.dumps(stats.model_dump()),
                    digest,
                    parent_dataset_id,
                    json.dumps(filter_meta or {}),
                    now,
                ),
            )

        ds = self.get_dataset(dataset_id)
        assert ds is not None
        return ds

    def list_datasets(self, project_id: str) -> list[DatasetOut]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM datasets WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
        return [self._row_to_model(r) for r in rows]

    def get_dataset(self, dataset_id: str) -> DatasetOut | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        return self._row_to_model(row) if row else None

    def load_dataframe(self, dataset_id: str) -> pd.DataFrame:
        ds = self.get_dataset(dataset_id)
        if ds is None:
            raise KeyError(f"Dataset not found: {dataset_id}")
        root = self.projects.project_root(ds.project_id)
        path = resolve_within(root, ds.relative_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file missing on disk: {ds.relative_path}")
        return pd.read_csv(path, encoding="utf-8", encoding_errors="replace")

    def filter_dataset(
        self, dataset_id: str, flt: DatasetFilterRequest
    ) -> pd.DataFrame:
        df = self.load_dataframe(dataset_id)
        return apply_dataset_filter(df, flt, text_col="text")

    def save_filtered_subset(
        self,
        dataset_id: str,
        subset_name: str,
        flt: DatasetFilterRequest,
    ) -> DatasetOut:
        parent = self.get_dataset(dataset_id)
        if parent is None:
            raise KeyError(f"Dataset not found: {dataset_id}")
        filtered_df = self.filter_dataset(dataset_id, flt)
        return self.register_dataframe(
            project_id=parent.project_id,
            name=subset_name,
            df=filtered_df,
            original_filename=f"subset_of_{parent.name}",
            source_format="filtered",
            text_field=parent.text_field,
            doc_id_field=parent.doc_id_field,
            raw_relative_path=parent.raw_relative_path,
            target_subdir="data/filtered",
            parent_dataset_id=parent.id,
            filter_meta=flt.model_dump(),
        )

    def delete_dataset(self, dataset_id: str, remove_file: bool = True) -> bool:
        ds = self.get_dataset(dataset_id)
        if ds is None:
            return False
        root = self.projects.project_root(ds.project_id)
        with self.db.connection() as conn:
            conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
        if remove_file:
            try:
                path = resolve_within(root, ds.relative_path)
                if path.exists() and path.is_file():
                    path.unlink()
            except Exception:
                pass
        return True
