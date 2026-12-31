"""Shared pytest fixtures creating isolated temporary TextLab runtimes."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from backend.app.core.config import Settings
from backend.app.services.runtime import TextLabRuntime


def make_zip(files: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            raw = data.encode("utf-8") if isinstance(data, str) else data
            zf.writestr(name, raw)
    return buf.getvalue()


@pytest.fixture()
def runtime(tmp_path: Path):
    settings = Settings(workspace_dir=tmp_path / "workspace")
    rt = TextLabRuntime(settings=settings)
    yield rt
    rt.shutdown()
