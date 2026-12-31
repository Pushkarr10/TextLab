"""Central configuration for TextLab (local-first defaults)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]


def _default_workspace_dir() -> Path:
    env_val = os.environ.get("TEXTLAB_WORKSPACE_DIR")
    return Path(env_val).resolve() if env_val else (ROOT_DIR / "workspace").resolve()


@dataclass(frozen=True)
class Settings:
    app_name: str = "TextLab"
    version: str = "0.2.0"
    host: str = "127.0.0.1"
    api_port: int = 8000
    workspace_dir: Path = field(default_factory=_default_workspace_dir)

    # Archive security limits
    max_zip_upload_bytes: int = 100 * 1024 * 1024          # 100 MB compressed
    max_zip_uncompressed_bytes: int = 300 * 1024 * 1024    # 300 MB total uncompressed
    max_zip_single_file_bytes: int = 100 * 1024 * 1024     # 100 MB per entry
    max_zip_entries: int = 2_000
    max_zip_compression_ratio: float = 100.0               # zip-bomb threshold

    # Execution defaults
    default_execution_timeout: float = 60.0
    max_dataframe_preview_rows: int = 200
    max_dataframe_preview_cols: int = 50
    max_output_text_chars: int = 200_000

    # Allowed dataset extensions
    supported_extensions: tuple[str, ...] = (".txt", ".csv", ".tsv", ".json", ".jsonl")

    @property
    def projects_dir(self) -> Path:
        return self.workspace_dir / "projects"

    @property
    def db_path(self) -> Path:
        return self.workspace_dir / "textlab.db"


def get_settings() -> Settings:
    settings = Settings()
    settings.workspace_dir.mkdir(parents=True, exist_ok=True)
    settings.projects_dir.mkdir(parents=True, exist_ok=True)
    return settings
