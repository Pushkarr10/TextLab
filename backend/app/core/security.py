"""Path-safety, slugification, and hashing utilities."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePosixPath


class PathSecurityError(ValueError):
    """Raised when a relative path or archive entry violates workspace boundaries."""


def slugify(name: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned[:64] or fallback


def safe_filename(name: str, fallback: str = "file") -> str:
    base = Path(name).name.replace("\\", "/").split("/")[-1]
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", base).strip("._-")
    if not stem or stem in {".", ".."}:
        return fallback
    return stem[:120]


def validate_archive_member_path(member_name: str) -> str:
    """Validate a ZIP member path against traversal, absolute paths, and drive letters."""
    if not member_name or "\x00" in member_name:
        raise PathSecurityError(f"Invalid archive entry name: {member_name!r}")

    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/"):
        raise PathSecurityError(f"Absolute path blocked in archive: {member_name!r}")

    # Block Windows drive letters (e.g. C:/foo or C:\foo)
    if re.match(r"^[a-zA-Z]:", normalized):
        raise PathSecurityError(f"Drive-prefixed path blocked in archive: {member_name!r}")

    posix = PurePosixPath(normalized)
    if any(part == ".." for part in posix.parts):
        raise PathSecurityError(f"Path traversal blocked in archive: {member_name!r}")

    clean_parts = [p for p in posix.parts if p not in ("", ".")]
    if not clean_parts:
        raise PathSecurityError(f"Empty path in archive: {member_name!r}")

    return "/".join(clean_parts)


def resolve_within(root: Path, relative_path: str) -> Path:
    """Resolve a user-supplied logical relative path strictly within `root`."""
    if not relative_path or "\x00" in relative_path:
        raise PathSecurityError("Path must be a non-empty relative path.")

    normalized = relative_path.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[a-zA-Z]:", normalized):
        raise PathSecurityError(f"Absolute paths are not allowed: {relative_path!r}")

    root_resolved = root.resolve()
    candidate = (root_resolved / normalized).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise PathSecurityError(f"Path escapes workspace root: {relative_path!r}") from exc
    return candidate


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()
