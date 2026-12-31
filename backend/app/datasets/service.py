"""Dataset registration, versioning, lineage, filtering, and immutable subset creation."""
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
from backend.app.datasets.filtering import apply_filters, parse_timestamp_series
from backend.app.datasets.stats import compute_dataset_stats
from backend.app.models.schemas import (
    DatasetFilterRequest,
    DatasetMetadataSummary,
    DatasetOut,
    DatasetStage,
    DatasetStats,
    FilterSummary,
)
from backend.app.services.project_service import ProjectService


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def compute_metadata_summary(
    df: pd.DataFrame,
    sender_col: str | None = "sender",
    timestamp_col: str | None = "timestamp",
) -> DatasetMetadataSummary:
    if df is None or df.empty:
        return DatasetMetadataSummary(columns=list(df.columns) if df is not None else [])

    columns = [str(c) for c in df.columns]
    has_sender = bool(sender_col and sender_col in df.columns)
    participants: list[str] = []
    if has_sender:
        counts = df[sender_col].fillna("(Unknown)").astype(str).value_counts()
        participants = [str(p) for p in counts.index.tolist()[:200]]

    has_ts = bool(timestamp_col and timestamp_col in df.columns)
    valid_ts = 0
    invalid_ts = 0
    date_min: str | None = None
    date_max: str | None = None
    if has_ts:
        parsed = parse_timestamp_series(df[timestamp_col])
        valid_mask = parsed.notna()
        valid_ts = int(valid_mask.sum())
        invalid_ts = int((~valid_mask).sum())
        if valid_ts > 0:
            date_min = parsed[valid_mask].min().isoformat(sep=" ", timespec="seconds")
            date_max = parsed[valid_mask].max().isoformat(sep=" ", timespec="seconds")
        else:
            has_ts = False

    record_type_counts: dict[str, int] = {}
    if "record_type" in df.columns:
        record_type_counts = {
            str(k): int(v) for k, v in df["record_type"].fillna("message").astype(str).value_counts().items()
        }
    multiline_count = int(df["is_multiline"].astype(bool).sum()) if "is_multiline" in df.columns else 0
    unparsed_count = int(record_type_counts.get("unparsed", 0))

    return DatasetMetadataSummary(
        columns=columns,
        has_sender=has_sender,
        participants=participants,
        participant_count=len(participants),
        has_timestamp=has_ts,
        valid_timestamps=valid_ts,
        invalid_timestamps=invalid_ts,
        date_min=date_min,
        date_max=date_max,
        record_type_counts=record_type_counts,
        multiline_count=multiline_count,
        unparsed_count=unparsed_count,
    )


class DatasetService:
    def __init__(self, db: Database, project_service: ProjectService) -> None:
        self.db = db
        self.projects = project_service

    def _row_to_model(self, row: sqlite3.Row) -> DatasetOut:
        keys = set(row.keys())
        stats_data = json.loads(row["stats_json"] or "{}")
        filter_meta = json.loads(row["filter_meta_json"] or "{}")
        proc_meta = json.loads(row["processing_meta_json"] or "{}") if "processing_meta_json" in keys else {}
        summary_data = json.loads(row["metadata_summary_json"] or "{}") if "metadata_summary_json" in keys else {}
        stage_val = row["stage"] if "stage" in keys and row["stage"] else ("filtered" if row["source_format"] == "filtered" else "raw")
        return DatasetOut(
            id=row["id"],
            project_id=row["project_id"],
            name=row["name"],
            original_filename=row["original_filename"],
            source_format=row["source_format"],
            stage=stage_val,
            version=int(row["version"]) if "version" in keys and row["version"] else 1,
            relative_path=row["relative_path"],
            raw_relative_path=row["raw_relative_path"] or "",
            text_field=row["text_field"],
            doc_id_field=row["doc_id_field"],
            sender_field=row["sender_field"] if "sender_field" in keys else None,
            timestamp_field=row["timestamp_field"] if "timestamp_field" in keys else None,
            num_documents=row["num_documents"],
            stats=DatasetStats(**stats_data),
            metadata_summary=DatasetMetadataSummary(**summary_data),
            sha256=row["sha256"] or "",
            parent_dataset_id=row["parent_dataset_id"],
            filter_meta=filter_meta,
            processing_meta=proc_meta,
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

    def _next_version(self, project_id: str, parent_dataset_id: str | None) -> int:
        if not parent_dataset_id:
            return 1
        parent = self.get_dataset(parent_dataset_id)
        if parent is None:
            return 1
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT MAX(version) AS mx FROM datasets WHERE project_id = ?",
                (project_id,),
            ).fetchone()
        max_v = int(row["mx"]) if row and row["mx"] else parent.version
        return max(parent.version + 1, max_v + 1)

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
        stage: DatasetStage = "raw",
        text_field: str = "text",
        doc_id_field: str | None = None,
        sender_field: str | None = None,
        timestamp_field: str | None = None,
        raw_relative_path: str = "",
        target_subdir: str = "data/processed",
        parent_dataset_id: str | None = None,
        filter_meta: dict[str, Any] | None = None,
        processing_meta: dict[str, Any] | None = None,
    ) -> DatasetOut:
        root = self.projects.project_root(project_id)
        final_name = self._unique_dataset_name(project_id, name)
        csv_path = self._unique_csv_path(root, target_subdir, final_name)

        # Save UTF-8 dataset CSV without touching original raw archive
        df.to_csv(csv_path, index=False, encoding="utf-8")
        rel_path = csv_path.resolve().relative_to(root.resolve()).as_posix()
        digest = sha256_file(csv_path)

        stats = compute_dataset_stats(df, text_col="text")
        meta_summary = compute_metadata_summary(df, sender_col=sender_field, timestamp_col=timestamp_field)
        version = self._next_version(project_id, parent_dataset_id)
        dataset_id = uuid.uuid4().hex[:12]
        now = _utc_now()

        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    id, project_id, name, original_filename, source_format,
                    stage, version, relative_path, raw_relative_path,
                    text_field, doc_id_field, sender_field, timestamp_field,
                    num_documents, stats_json, sha256, parent_dataset_id,
                    filter_meta_json, processing_meta_json, metadata_summary_json,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    project_id,
                    final_name,
                    original_filename,
                    source_format,
                    stage,
                    version,
                    rel_path,
                    raw_relative_path,
                    text_field,
                    doc_id_field,
                    sender_field,
                    timestamp_field,
                    int(len(df)),
                    json.dumps(stats.model_dump()),
                    digest,
                    parent_dataset_id,
                    json.dumps(filter_meta or {}),
                    json.dumps(processing_meta or {}),
                    json.dumps(meta_summary.model_dump()),
                    now,
                ),
            )

        ds = self.get_dataset(dataset_id)
        assert ds is not None
        return ds

    def list_datasets(self, project_id: str, stage: DatasetStage | None = None) -> list[DatasetOut]:
        with self.db.connection() as conn:
            if stage:
                rows = conn.execute(
                    "SELECT * FROM datasets WHERE project_id = ? AND stage = ? ORDER BY version DESC, created_at DESC",
                    (project_id, stage),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM datasets WHERE project_id = ? ORDER BY version DESC, created_at DESC",
                    (project_id,),
                ).fetchall()
        return [self._row_to_model(r) for r in rows]

    def get_dataset(self, dataset_id: str) -> DatasetOut | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        return self._row_to_model(row) if row else None

    def get_root_dataset(self, dataset_id: str) -> DatasetOut | None:
        """Walk parent_dataset_id back to the original raw dataset."""
        seen: set[str] = set()
        current = self.get_dataset(dataset_id)
        while current and current.parent_dataset_id and current.parent_dataset_id not in seen:
            seen.add(current.id)
            parent = self.get_dataset(current.parent_dataset_id)
            if parent is None:
                break
            current = parent
        return current

    def get_lineage(self, dataset_id: str) -> list[DatasetOut]:
        """Return ordered chain [root, ..., current]."""
        chain: list[DatasetOut] = []
        seen: set[str] = set()
        current = self.get_dataset(dataset_id)
        while current and current.id not in seen:
            seen.add(current.id)
            chain.append(current)
            if not current.parent_dataset_id:
                break
            current = self.get_dataset(current.parent_dataset_id)
        chain.reverse()
        return chain

    def load_dataframe(self, dataset_id: str) -> pd.DataFrame:
        ds = self.get_dataset(dataset_id)
        if ds is None:
            raise KeyError(f"Dataset not found: {dataset_id}")
        root = self.projects.project_root(ds.project_id)
        path = resolve_within(root, ds.relative_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file missing on disk: {ds.relative_path}")
        return pd.read_csv(path, encoding="utf-8", encoding_errors="replace")

    def filter_with_summary(
        self, dataset_id: str, flt: DatasetFilterRequest
    ) -> tuple[pd.DataFrame, FilterSummary]:
        ds = self.get_dataset(dataset_id)
        if ds is None:
            raise KeyError(f"Dataset not found: {dataset_id}")
        df = self.load_dataframe(dataset_id)
        return apply_filters(
            df,
            flt,
            text_col="text",
            sender_col=ds.sender_field,
            timestamp_col=ds.timestamp_field,
        )

    def filter_dataset(self, dataset_id: str, flt: DatasetFilterRequest) -> pd.DataFrame:
        filtered_df, _ = self.filter_with_summary(dataset_id, flt)
        return filtered_df

    def save_filtered_subset(
        self,
        dataset_id: str,
        subset_name: str,
        flt: DatasetFilterRequest,
    ) -> DatasetOut:
        parent = self.get_dataset(dataset_id)
        if parent is None:
            raise KeyError(f"Dataset not found: {dataset_id}")
        filtered_df, summary = self.filter_with_summary(dataset_id, flt)
        return self.register_dataframe(
            project_id=parent.project_id,
            name=subset_name,
            df=filtered_df,
            original_filename=f"filtered_from_{parent.name}",
            source_format="filtered",
            stage="filtered",
            text_field=parent.text_field,
            doc_id_field=parent.doc_id_field,
            sender_field=parent.sender_field,
            timestamp_field=parent.timestamp_field,
            raw_relative_path=parent.raw_relative_path,
            target_subdir="data/filtered",
            parent_dataset_id=parent.id,
            filter_meta={"request": flt.model_dump(), "summary": summary.model_dump()},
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
