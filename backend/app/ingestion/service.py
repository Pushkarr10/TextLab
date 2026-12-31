"""End-to-end ingestion orchestration preserving untouched raw archives."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.security import safe_filename, slugify
from backend.app.datasets.service import DatasetService
from backend.app.ingestion.parsers import detect_schema, parse_files_to_dataframe
from backend.app.ingestion.zip_guard import (
    FORMAT_MAP,
    inspect_zip_bytes,
    safe_extract_selected,
)
from backend.app.models.schemas import ArchiveInspection, DatasetOut
from backend.app.services.project_service import ProjectService


class IngestionService:
    def __init__(
        self,
        settings: Settings,
        project_service: ProjectService,
        dataset_service: DatasetService,
    ) -> None:
        self.settings = settings
        self.projects = project_service
        self.datasets = dataset_service

    def inspect_zip(self, archive_bytes: bytes, archive_name: str) -> ArchiveInspection:
        return inspect_zip_bytes(archive_bytes, safe_filename(archive_name, "upload.zip"), self.settings)

    def _unique_subdir(self, base_dir: Path, name: str) -> Path:
        base_dir.mkdir(parents=True, exist_ok=True)
        slug = slugify(name, "upload")
        candidate = base_dir / slug
        if not candidate.exists():
            return candidate
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        candidate = base_dir / f"{slug}_{stamp}"
        idx = 2
        while candidate.exists():
            candidate = base_dir / f"{slug}_{stamp}_{idx}"
            idx += 1
        return candidate

    def extract_and_detect_schema(
        self,
        project_id: str,
        archive_bytes: bytes,
        archive_name: str,
        selected_members: list[str],
    ) -> dict[str, Any]:
        """Store raw ZIP + extract user-selected entries without overwriting existing data."""
        root = self.projects.project_root(project_id)
        safe_zip_name = safe_filename(archive_name, "upload.zip")
        if not safe_zip_name.lower().endswith(".zip"):
            safe_zip_name += ".zip"

        batch_dir = self._unique_subdir(root / "data" / "raw", Path(safe_zip_name).stem)
        batch_dir.mkdir(parents=True, exist_ok=True)

        # Preserve original archive bytes untouched
        raw_archive_path = batch_dir / safe_zip_name
        raw_archive_path.write_bytes(archive_bytes)

        extract_dir = batch_dir / "extracted"
        extracted_paths, errors = safe_extract_selected(
            archive_bytes, selected_members, extract_dir, self.settings
        )

        file_schemas: list[dict[str, Any]] = []
        for path in extracted_paths:
            fmt = FORMAT_MAP.get(path.suffix.lower(), "unsupported")
            schema = detect_schema(path, fmt)
            rel = path.resolve().relative_to(root.resolve()).as_posix()
            file_schemas.append({"relative_path": rel, "filename": path.name, **schema})

        return {
            "raw_batch_rel": batch_dir.resolve().relative_to(root.resolve()).as_posix(),
            "raw_archive_rel": raw_archive_path.resolve().relative_to(root.resolve()).as_posix(),
            "extracted_files": file_schemas,
            "errors": errors,
        }

    def register_from_extracted(
        self,
        project_id: str,
        dataset_name: str,
        original_filename: str,
        raw_archive_rel: str,
        extracted_rel_paths: list[str],
        text_field: str = "text",
        doc_id_field: str | None = None,
        sender_field: str | None = None,
        timestamp_field: str | None = None,
        txt_line_mode: bool = False,
    ) -> tuple[DatasetOut, list[str]]:
        root = self.projects.project_root(project_id)
        file_pairs: list[tuple[Path, str]] = []
        formats: set[str] = set()
        for rel in extracted_rel_paths:
            p = (root / rel).resolve()
            if not p.is_relative_to(root.resolve()) or not p.exists():
                raise FileNotFoundError(f"Extracted file missing: {rel}")
            fmt = FORMAT_MAP.get(p.suffix.lower(), "unsupported")
            file_pairs.append((p, fmt))
            formats.add(fmt)

        df, parse_errors = parse_files_to_dataframe(
            file_pairs,
            text_field=text_field,
            doc_id_field=doc_id_field or None,
            sender_field=sender_field or None,
            timestamp_field=timestamp_field or None,
            txt_line_mode=txt_line_mode,
        )
        source_format = next(iter(formats)) if len(formats) == 1 else "mixed"
        dataset = self.datasets.register_dataframe(
            project_id=project_id,
            name=dataset_name,
            df=df,
            original_filename=original_filename,
            source_format=source_format,
            stage="raw",
            text_field=text_field,
            doc_id_field=doc_id_field or None,
            sender_field="sender" if sender_field and "sender" in df.columns else None,
            timestamp_field="timestamp" if timestamp_field and "timestamp" in df.columns else None,
            raw_relative_path=raw_archive_rel,
            target_subdir="data/processed",
        )
        return dataset, parse_errors

    def ingest_zip_direct(
        self,
        project_id: str,
        dataset_name: str,
        archive_bytes: bytes,
        archive_name: str,
        selected_members: list[str],
        text_field: str = "text",
        doc_id_field: str | None = None,
        sender_field: str | None = None,
        timestamp_field: str | None = None,
        txt_line_mode: bool = False,
    ) -> tuple[DatasetOut, list[str]]:
        """Convenience one-step helper used by tests & API."""
        result = self.extract_and_detect_schema(
            project_id, archive_bytes, archive_name, selected_members
        )
        rel_paths = [f["relative_path"] for f in result["extracted_files"]]
        ds, parse_errors = self.register_from_extracted(
            project_id=project_id,
            dataset_name=dataset_name,
            original_filename=archive_name,
            raw_archive_rel=result["raw_archive_rel"],
            extracted_rel_paths=rel_paths,
            text_field=text_field,
            doc_id_field=doc_id_field,
            sender_field=sender_field,
            timestamp_field=timestamp_field,
            txt_line_mode=txt_line_mode,
        )
        return ds, result["errors"] + parse_errors
