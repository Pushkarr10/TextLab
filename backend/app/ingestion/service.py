"""End-to-end ingestion orchestration preserving untouched raw archives."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.security import safe_filename, slugify
from backend.app.datasets.service import DatasetService
from backend.app.ingestion.parsers import detect_schema, parse_files_to_dataframe
from backend.app.ingestion.txt_parser import (
    DateOrder,
    ParseResult,
    ParserProfile,
    parse_raw_text,
    write_jsonl_records,
)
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

    def register_raw_text_dataset(
        self,
        project_id: str,
        dataset_name: str,
        raw_bytes: bytes,
        source_filename: str,
        profile: ParserProfile = "auto",
        date_order: DateOrder = "auto",
        encoding: str = "auto",
        raw_archive_bytes: bytes | None = None,
        raw_archive_name: str | None = None,
    ) -> tuple[DatasetOut, ParseResult]:
        """First-step raw TXT ingestion: preserve untouched original, parse, store JSONL + CSV & register."""
        root = self.projects.project_root(project_id)
        safe_txt_name = safe_filename(source_filename, "chat.txt")
        batch_dir = self._unique_subdir(root / "data" / "raw", Path(safe_txt_name).stem)
        batch_dir.mkdir(parents=True, exist_ok=True)

        # Preserve original raw TXT (and original ZIP if uploaded via ZIP) untouched
        raw_txt_path = batch_dir / safe_txt_name
        raw_txt_path.write_bytes(raw_bytes)
        raw_ref = raw_txt_path.resolve().relative_to(root.resolve()).as_posix()

        if raw_archive_bytes is not None and raw_archive_name:
            safe_zip = safe_filename(raw_archive_name, "upload.zip")
            raw_zip_path = batch_dir / safe_zip
            raw_zip_path.write_bytes(raw_archive_bytes)
            raw_ref = raw_zip_path.resolve().relative_to(root.resolve()).as_posix()

        parsed = parse_raw_text(
            raw_bytes,
            source_file=safe_txt_name,
            profile=profile,
            date_order=date_order,
            encoding=encoding,
        )

        # Save parsing config & warnings alongside untouched raw file
        config_path = batch_dir / "parsing_config.json"
        config_path.write_text(json.dumps(parsed.summary_dict(), indent=2), encoding="utf-8")

        # Save normalized JSONL representation in data/processed/ for structured inspection
        jsonl_slug = slugify(dataset_name, "dataset")
        processed_dir = root / "data" / "processed"
        processed_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = processed_dir / f"{jsonl_slug}.jsonl"
        idx = 2
        while jsonl_path.exists():
            jsonl_path = processed_dir / f"{jsonl_slug}_{idx}.jsonl"
            idx += 1
        write_jsonl_records(parsed.df, jsonl_path)

        has_sender = "sender" in parsed.df.columns and parsed.df["sender"].notna().any()
        has_ts = "timestamp" in parsed.df.columns and parsed.df["timestamp"].notna().any()

        ds = self.datasets.register_dataframe(
            project_id=project_id,
            name=dataset_name,
            df=parsed.df,
            original_filename=raw_archive_name or source_filename,
            source_format="txt_parsed",
            stage="raw",
            text_field="text",
            doc_id_field="message_id",
            sender_field="sender" if has_sender else None,
            timestamp_field="timestamp" if has_ts else None,
            raw_relative_path=raw_ref,
            target_subdir="data/processed",
            processing_meta={
                "parser": parsed.summary_dict(),
                "jsonl_path": jsonl_path.resolve().relative_to(root.resolve()).as_posix(),
            },
        )
        return ds, parsed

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
