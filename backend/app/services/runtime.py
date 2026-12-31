"""Singleton runtime wiring all TextLab services for zero-hop Streamlit & Starlette API."""
from __future__ import annotations

from backend.app.core.config import Settings, get_settings
from backend.app.core.database import Database
from backend.app.datasets.service import DatasetService
from backend.app.execution.kernel_manager import KernelPool
from backend.app.experiments.service import ExperimentService
from backend.app.ingestion.service import IngestionService
from backend.app.services.file_service import FileService
from backend.app.services.project_service import ProjectService


class TextLabRuntime:
    """Shared local backend container with zero HTTP overhead when called in-process."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.db = Database(self.settings.db_path)
        self.projects = ProjectService(self.settings, self.db)
        self.files = FileService(self.projects)
        self.datasets = DatasetService(self.db, self.projects)
        self.ingestion = IngestionService(self.settings, self.projects, self.datasets)
        self.kernels = KernelPool(self.settings, self.db, self.projects)
        self.experiments = ExperimentService(self.db, self.projects, self.datasets)

    def shutdown(self) -> None:
        self.kernels.shutdown_all()
