"""Integration tests for the Starlette ASGI REST API endpoints."""
from __future__ import annotations

from starlette.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.tests.conftest import make_zip


def test_api_health_project_ingest_and_filter(tmp_path):
    app = create_app(settings=Settings(workspace_dir=tmp_path / "api_ws"))
    with TestClient(app) as client:
        assert client.get("/api/health").json()["api_engine"] == "starlette-asgi"

        # Create project
        res = client.post("/api/projects", json={"name": "api_proj", "description": "test"})
        assert res.status_code == 201
        pid = res.json()["id"]

        # Inspect ZIP
        zip_bytes = make_zip({"notes.csv": "id,text\n1,hello world\n2,textlab api test\n"})
        insp = client.post(
            f"/api/projects/{pid}/datasets/inspect-zip",
            files={"file": ("notes.zip", zip_bytes, "application/zip")},
        )
        assert insp.status_code == 200
        assert insp.json()["supported_entries"] == 1

        # Extract & register
        ext = client.post(
            f"/api/projects/{pid}/datasets/extract",
            files={"file": ("notes.zip", zip_bytes, "application/zip")},
            data={
                "selected_members": '["notes.csv"]',
                "dataset_name": "notes_ds",
                "text_field": "text",
                "doc_id_field": "id",
            },
        )
        assert ext.status_code == 201
        ds_id = ext.json()["dataset"]["id"]

        # Filter & preview
        flt = client.post(f"/api/datasets/{ds_id}/filter", json={"search": "textlab"})
        assert flt.status_code == 200
        assert flt.json()["matched"] == 1

        # Templates
        tpl = client.get("/api/templates")
        assert tpl.status_code == 200
        assert len(tpl.json()["templates"]) == 12
