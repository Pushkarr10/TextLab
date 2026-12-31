"""Tests for project provisioning, path safety, persistence, and experiments."""
from __future__ import annotations

import pytest

from backend.app.core.config import Settings
from backend.app.core.security import PathSecurityError
from backend.app.models.schemas import ExperimentCreate, ProjectCreate
from backend.app.services.runtime import TextLabRuntime


def test_project_provisioning_and_persistence(tmp_path):
    settings = Settings(workspace_dir=tmp_path / "ws")
    rt1 = TextLabRuntime(settings=settings)
    proj = rt1.projects.create_project(ProjectCreate(name="NLP Study", description="First lab"))
    root = rt1.projects.project_root(proj.id)
    for sub in ("data/raw", "data/processed", "data/filtered", "scripts", "outputs/plots", "experiments"):
        assert (root / sub).is_dir()

    script_rel = rt1.files.create_script(proj.id, "exp_one.py", "x = 42\nprint(x)\n")
    exp = rt1.experiments.create_experiment(
        proj.id,
        ExperimentCreate(
            name="baseline",
            description="Initial check",
            script_path=script_rel,
            status="completed",
            duration_ms=12.5,
            stdout="42\n",
            metrics={"accuracy": 0.91},
        ),
    )
    assert exp.script_sha256 != ""
    assert (root / "experiments" / f"{exp.id}.json").exists()
    rt1.shutdown()

    # Re-open runtime from same workspace (simulates app restart)
    rt2 = TextLabRuntime(settings=settings)
    try:
        loaded_projects = rt2.projects.list_projects()
        assert len(loaded_projects) == 1
        assert loaded_projects[0].name == "NLP Study"
        assert "x = 42" in rt2.files.read_text(proj.id, script_rel)
        loaded_exps = rt2.experiments.list_experiments(proj.id)
        assert len(loaded_exps) == 1
        assert loaded_exps[0].metrics == {"accuracy": 0.91}
    finally:
        rt2.shutdown()


def test_file_service_blocks_path_escape(runtime):
    proj = runtime.projects.create_project(ProjectCreate(name="sec_proj"))
    with pytest.raises(PathSecurityError):
        runtime.files.read_text(proj.id, "../../secret.txt")
    with pytest.raises(PathSecurityError):
        runtime.files.write_text(proj.id, "../outside.py", "bad")
    with pytest.raises(PathSecurityError):
        runtime.files.list_dir(proj.id, "../../")
