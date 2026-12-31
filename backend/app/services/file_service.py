"""Workspace File Manager confined strictly to the active project directory."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from backend.app.core.security import PathSecurityError, resolve_within, safe_filename
from backend.app.models.schemas import FileEntry
from backend.app.services.project_service import ProjectService


class FileService:
    def __init__(self, project_service: ProjectService) -> None:
        self.projects = project_service

    def _root(self, project_id: str) -> Path:
        return self.projects.project_root(project_id)

    def list_dir(self, project_id: str, rel_dir: str = ".") -> list[FileEntry]:
        root = self._root(project_id)
        target = root if rel_dir in ("", ".") else resolve_within(root, rel_dir)
        if not target.exists():
            return []
        if not target.is_dir():
            raise ValueError(f"Not a directory: {rel_dir}")

        entries: list[FileEntry] = []
        for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            stat = item.stat()
            rel = item.resolve().relative_to(root.resolve()).as_posix()
            entries.append(
                FileEntry(
                    name=item.name,
                    relative_path=rel,
                    is_dir=item.is_dir(),
                    size_bytes=0 if item.is_dir() else stat.st_size,
                    extension="" if item.is_dir() else item.suffix.lower(),
                    modified_at=datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat(timespec="seconds"),
                )
            )
        return entries

    def list_scripts(self, project_id: str) -> list[str]:
        root = self._root(project_id)
        scripts_dir = root / "scripts"
        if not scripts_dir.exists():
            return []
        return sorted(
            p.resolve().relative_to(root.resolve()).as_posix()
            for p in scripts_dir.rglob("*.py")
            if p.is_file()
        )

    def read_text(self, project_id: str, rel_path: str, max_bytes: int = 2_000_000) -> str:
        target = resolve_within(self._root(project_id), rel_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        if target.stat().st_size > max_bytes:
            raise ValueError(f"File exceeds preview limit ({max_bytes} bytes): {rel_path}")
        return target.read_text(encoding="utf-8", errors="replace")

    def read_bytes(self, project_id: str, rel_path: str) -> bytes:
        target = resolve_within(self._root(project_id), rel_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        return target.read_bytes()

    def write_text(
        self,
        project_id: str,
        rel_path: str,
        content: str,
        overwrite: bool = True,
    ) -> str:
        root = self._root(project_id)
        target = resolve_within(root, rel_path)
        if target.exists() and not overwrite:
            raise FileExistsError(f"File already exists: {rel_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target.resolve().relative_to(root.resolve()).as_posix()

    def create_script(
        self,
        project_id: str,
        filename: str,
        content: str = "",
        overwrite: bool = False,
    ) -> str:
        clean = safe_filename(filename, fallback="script.py")
        if not clean.endswith(".py"):
            clean = f"{clean}.py"
        return self.write_text(project_id, f"scripts/{clean}", content, overwrite=overwrite)

    def delete_file(self, project_id: str, rel_path: str) -> None:
        root = self._root(project_id)
        target = resolve_within(root, rel_path)
        if target == root:
            raise PathSecurityError("Cannot delete project root directory.")
        if not target.exists():
            raise FileNotFoundError(f"File not found: {rel_path}")
        if target.is_dir():
            raise ValueError("Directory deletion is disabled for safety; delete individual files.")
        target.unlink()
