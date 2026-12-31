"""Safe ZIP inspection and controlled extraction with ZIP-bomb & traversal guards."""
from __future__ import annotations

import io
import stat
import zipfile
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.core.security import (
    PathSecurityError,
    resolve_within,
    validate_archive_member_path,
)
from backend.app.models.schemas import ArchiveEntry, ArchiveInspection

FORMAT_MAP = {
    ".txt": "txt",
    ".csv": "csv",
    ".tsv": "tsv",
    ".json": "json",
    ".jsonl": "jsonl",
}


class ArchiveValidationError(ValueError):
    """Raised when an uploaded archive is malformed, unsafe, or exceeds policy limits."""


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    return stat.S_ISLNK(mode)


def inspect_zip_bytes(
    archive_bytes: bytes,
    archive_name: str,
    settings: Settings,
) -> ArchiveInspection:
    if len(archive_bytes) > settings.max_zip_upload_bytes:
        raise ArchiveValidationError(
            f"Archive size ({len(archive_bytes):,} bytes) exceeds limit "
            f"({settings.max_zip_upload_bytes:,} bytes)."
        )

    try:
        zf = zipfile.ZipFile(io.BytesIO(archive_bytes), mode="r")
    except zipfile.BadZipFile as exc:
        raise ArchiveValidationError(f"Corrupted or invalid ZIP archive: {exc}") from exc

    entries: list[ArchiveEntry] = []
    rejected: list[str] = []
    errors: list[str] = []
    total_compressed = 0
    total_uncompressed = 0

    with zf:
        infos = zf.infolist()
        if len(infos) > settings.max_zip_entries:
            raise ArchiveValidationError(
                f"Archive contains {len(infos)} entries, exceeding max {settings.max_zip_entries}."
            )

        for info in infos:
            if info.is_dir():
                continue

            try:
                clean_path = validate_archive_member_path(info.filename)
            except PathSecurityError as exc:
                rejected.append(f"{info.filename} — {exc}")
                continue

            # Ignore macOS metadata folders silently in supported flag
            if clean_path.startswith("__MACOSX/") or Path(clean_path).name.startswith("._"):
                rejected.append(f"{clean_path} — skipped OS metadata file")
                continue

            if _is_symlink(info):
                rejected.append(f"{clean_path} — symlinks are blocked for security")
                continue

            if info.flag_bits & 0x1:
                rejected.append(f"{clean_path} — encrypted entries are not supported")
                continue

            comp = max(info.compress_size, 0)
            uncomp = max(info.file_size, 0)
            ratio = (uncomp / comp) if comp > 0 else float(uncomp > 0)

            total_compressed += comp
            total_uncompressed += uncomp

            warning = ""
            if uncomp > settings.max_zip_single_file_bytes:
                rejected.append(
                    f"{clean_path} — uncompressed size ({uncomp:,} B) exceeds single-file limit"
                )
                continue
            if comp > 0 and ratio > settings.max_zip_compression_ratio and uncomp > 1_000_000:
                rejected.append(
                    f"{clean_path} — suspicious compression ratio ({ratio:.1f}x, possible ZIP bomb)"
                )
                continue

            ext = Path(clean_path).suffix.lower()
            fmt = FORMAT_MAP.get(ext, "unsupported")
            supported = fmt != "unsupported"
            if not supported:
                warning = f"Unsupported format '{ext or 'none'}'"

            entries.append(
                ArchiveEntry(
                    member_path=clean_path,
                    filename=Path(clean_path).name,
                    extension=ext,
                    format=fmt,
                    compressed_size=comp,
                    uncompressed_size=uncomp,
                    compression_ratio=round(ratio, 2),
                    supported=supported,
                    warning=warning,
                )
            )

        if total_uncompressed > settings.max_zip_uncompressed_bytes:
            raise ArchiveValidationError(
                f"Total uncompressed size ({total_uncompressed:,} bytes) exceeds safety limit "
                f"({settings.max_zip_uncompressed_bytes:,} bytes)."
            )

        bad_member = zf.testzip()
        if bad_member is not None:
            errors.append(f"CRC integrity check failed for entry: {bad_member}")

    supported_count = sum(1 for e in entries if e.supported)
    return ArchiveInspection(
        archive_name=archive_name,
        total_entries=len(entries),
        supported_entries=supported_count,
        total_compressed_bytes=total_compressed,
        total_uncompressed_bytes=total_uncompressed,
        entries=entries,
        rejected_entries=rejected,
        errors=errors,
    )


def safe_extract_selected(
    archive_bytes: bytes,
    selected_members: list[str],
    dest_dir: Path,
    settings: Settings,
) -> tuple[list[Path], list[str]]:
    """Extract only validated, user-selected members into `dest_dir` with bounded reads."""
    if not selected_members:
        raise ValueError("No files selected for extraction.")

    dest_dir = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    selected_set = set(selected_members)

    extracted: list[Path] = []
    errors: list[str] = []
    written_total = 0

    try:
        zf = zipfile.ZipFile(io.BytesIO(archive_bytes), mode="r")
    except zipfile.BadZipFile as exc:
        raise ArchiveValidationError(f"Corrupted ZIP archive: {exc}") from exc

    with zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            try:
                clean_path = validate_archive_member_path(info.filename)
            except PathSecurityError:
                continue
            if clean_path not in selected_set:
                continue

            if _is_symlink(info):
                errors.append(f"Skipped symlink: {clean_path}")
                continue
            if info.flag_bits & 0x1:
                errors.append(f"Skipped encrypted entry: {clean_path}")
                continue

            ext = Path(clean_path).suffix.lower()
            if ext not in FORMAT_MAP:
                errors.append(f"Skipped unsupported extension: {clean_path}")
                continue

            target = resolve_within(dest_dir, clean_path)
            target.parent.mkdir(parents=True, exist_ok=True)

            try:
                with zf.open(info, "r") as src, target.open("wb") as out:
                    entry_written = 0
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        entry_written += len(chunk)
                        written_total += len(chunk)
                        if entry_written > settings.max_zip_single_file_bytes:
                            raise ArchiveValidationError(
                                f"Entry exceeded single-file size limit during extraction: {clean_path}"
                            )
                        if written_total > settings.max_zip_uncompressed_bytes:
                            raise ArchiveValidationError(
                                "Archive exceeded total uncompressed extraction limit."
                            )
                        out.write(chunk)
                extracted.append(target)
            except ArchiveValidationError:
                if target.exists():
                    target.unlink(missing_ok=True)
                raise
            except Exception as exc:
                if target.exists():
                    target.unlink(missing_ok=True)
                errors.append(f"Failed extracting {clean_path}: {exc}")

    return extracted, errors
