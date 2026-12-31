"""Low-latency Starlette REST + WebSocket API routes backed by TextLabRuntime."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from pydantic import ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from backend.app.core.security import PathSecurityError
from backend.app.experiments.catalog import CATALOG, CATEGORIES
from backend.app.ingestion.zip_guard import ArchiveValidationError
from backend.app.intelligence.conversational import analyze_conversational
from backend.app.intelligence.emojis import analyze_emojis
from backend.app.intelligence.expressions import track_expressions
from backend.app.intelligence.ngrams import analyze_ngrams
from backend.app.intelligence.overview import compute_overview
from backend.app.intelligence.temporal import analyze_temporal
from backend.app.intelligence.vocabulary import analyze_vocabulary
from backend.app.models.schemas import (
    DatasetFilterRequest,
    ExecuteRequest,
    ExperimentCreate,
    OutputItem,
    PreprocessingConfig,
    ProjectCreate,
    SaveSubsetRequest,
)
from backend.app.preprocessing.pipeline import run_preprocessing
from backend.app.services.runtime import TextLabRuntime
from backend.app.services.templates import get_template, list_templates


def _rt(request: Request) -> TextLabRuntime:
    return request.app.state.runtime


def _err(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status_code)


async def health(request: Request) -> JSONResponse:
    rt = _rt(request)
    return JSONResponse(
        {
            "status": "ok",
            "app": rt.settings.app_name,
            "version": rt.settings.version,
            "api_engine": "starlette-asgi",
            "active_kernels": rt.kernels.active_count(),
        }
    )


async def list_projects(request: Request) -> JSONResponse:
    rt = _rt(request)
    return JSONResponse([p.model_dump() for p in rt.projects.list_projects()])


async def create_project(request: Request) -> JSONResponse:
    rt = _rt(request)
    try:
        payload = ProjectCreate.model_validate(await request.json())
        proj = rt.projects.create_project(payload)
        return JSONResponse(proj.model_dump(), status_code=201)
    except ValidationError as exc:
        return _err(str(exc), 422)
    except ValueError as exc:
        return _err(str(exc), 409)


async def get_project(request: Request) -> JSONResponse:
    rt = _rt(request)
    proj = rt.projects.get_project(request.path_params["project_id"])
    if proj is None:
        return _err("Project not found", 404)
    return JSONResponse(proj.model_dump())


async def delete_project(request: Request) -> JSONResponse:
    rt = _rt(request)
    pid = request.path_params["project_id"]
    rt.kernels.shutdown_project(pid)
    deleted = rt.projects.delete_project(pid)
    if not deleted:
        return _err("Project not found", 404)
    return JSONResponse({"deleted": True, "project_id": pid})


async def inspect_zip(request: Request) -> JSONResponse:
    rt = _rt(request)
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return _err("Missing multipart field 'file'", 400)
    raw = await upload.read()
    try:
        inspection = rt.ingestion.inspect_zip(raw, getattr(upload, "filename", "upload.zip"))
        return JSONResponse(inspection.model_dump())
    except ArchiveValidationError as exc:
        return _err(str(exc), 400)


async def extract_zip(request: Request) -> JSONResponse:
    rt = _rt(request)
    pid = request.path_params["project_id"]
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return _err("Missing multipart field 'file'", 400)
    selected_raw = str(form.get("selected_members", "[]"))
    dataset_name = str(form.get("dataset_name", "dataset"))
    text_field = str(form.get("text_field", "text"))
    doc_id_field = str(form.get("doc_id_field", "")).strip() or None
    sender_field = str(form.get("sender_field", "")).strip() or None
    timestamp_field = str(form.get("timestamp_field", "")).strip() or None
    txt_line_mode = str(form.get("txt_line_mode", "false")).lower() == "true"

    try:
        selected = json.loads(selected_raw)
        raw = await upload.read()
        ds, errors = rt.ingestion.ingest_zip_direct(
            project_id=pid,
            dataset_name=dataset_name,
            archive_bytes=raw,
            archive_name=getattr(upload, "filename", "upload.zip"),
            selected_members=selected,
            text_field=text_field,
            doc_id_field=doc_id_field,
            sender_field=sender_field,
            timestamp_field=timestamp_field,
            txt_line_mode=txt_line_mode,
        )
        return JSONResponse({"dataset": ds.model_dump(), "errors": errors}, status_code=201)
    except KeyError as exc:
        return _err(str(exc), 404)
    except (ArchiveValidationError, ValueError, json.JSONDecodeError) as exc:
        return _err(str(exc), 400)


async def list_datasets(request: Request) -> JSONResponse:
    rt = _rt(request)
    pid = request.path_params["project_id"]
    if rt.projects.get_project(pid) is None:
        return _err("Project not found", 404)
    return JSONResponse([d.model_dump() for d in rt.datasets.list_datasets(pid)])


async def get_dataset_stats(request: Request) -> JSONResponse:
    rt = _rt(request)
    ds = rt.datasets.get_dataset(request.path_params["dataset_id"])
    if ds is None:
        return _err("Dataset not found", 404)
    return JSONResponse(ds.stats.model_dump())


async def preview_dataset(request: Request) -> JSONResponse:
    rt = _rt(request)
    ds_id = request.path_params["dataset_id"]
    limit = min(500, max(1, int(request.query_params.get("limit", "50"))))
    offset = max(0, int(request.query_params.get("offset", "0")))
    try:
        df = rt.datasets.load_dataframe(ds_id)
        sliced = df.iloc[offset : offset + limit]
        return JSONResponse(
            {
                "total": int(len(df)),
                "columns": [str(c) for c in df.columns],
                "rows": json.loads(sliced.to_json(orient="records", default_handler=str)),
            }
        )
    except KeyError as exc:
        return _err(str(exc), 404)
    except FileNotFoundError as exc:
        return _err(str(exc), 404)


async def filter_dataset(request: Request) -> JSONResponse:
    rt = _rt(request)
    ds_id = request.path_params["dataset_id"]
    try:
        flt = DatasetFilterRequest.model_validate(await request.json())
        df, summary = rt.datasets.filter_with_summary(ds_id, flt)
        return JSONResponse(
            {
                "matched": int(len(df)),
                "summary": summary.model_dump(),
                "rows": json.loads(df.head(200).to_json(orient="records", default_handler=str)),
            }
        )
    except KeyError as exc:
        return _err(str(exc), 404)
    except (ValidationError, ValueError) as exc:
        return _err(str(exc), 400)


async def dataset_intelligence(request: Request) -> JSONResponse:
    rt = _rt(request)
    ds_id = request.path_params["dataset_id"]
    ds = rt.datasets.get_dataset(ds_id)
    if ds is None:
        return _err("Dataset not found", 404)
    df = rt.datasets.load_dataframe(ds_id)
    section = request.query_params.get("section", "overview")
    if section == "overview":
        return JSONResponse(compute_overview(df, sender_col=ds.sender_field, timestamp_col=ds.timestamp_field))
    if section == "temporal":
        grouping = request.query_params.get("grouping", "day")
        return JSONResponse(analyze_temporal(df, timestamp_col=ds.timestamp_field, sender_col=ds.sender_field, grouping=grouping))  # type: ignore[arg-type]
    if section == "vocabulary":
        top_n = int(request.query_params.get("top_n", "20"))
        return JSONResponse(analyze_vocabulary(df, top_n=top_n))
    if section == "ngrams":
        n = int(request.query_params.get("n", "2"))
        return JSONResponse(analyze_ngrams(df, n=n, sender_col=ds.sender_field, timestamp_col=ds.timestamp_field))
    if section == "emojis":
        return JSONResponse(analyze_emojis(df, sender_col=ds.sender_field, timestamp_col=ds.timestamp_field))
    if section == "conversational":
        return JSONResponse(analyze_conversational(df, sender_col=ds.sender_field, timestamp_col=ds.timestamp_field))
    if section == "expressions":
        raw_expr = request.query_params.get("q", "")
        exprs = [e.strip() for e in raw_expr.split(",") if e.strip()]
        return JSONResponse(track_expressions(df, exprs, sender_col=ds.sender_field, timestamp_col=ds.timestamp_field))
    return _err(f"Unknown section: {section}", 400)


async def preprocess_dataset(request: Request) -> JSONResponse:
    rt = _rt(request)
    ds_id = request.path_params["dataset_id"]
    parent = rt.datasets.get_dataset(ds_id)
    if parent is None:
        return _err("Dataset not found", 404)
    try:
        body = await request.json()
        cfg = PreprocessingConfig.model_validate(body.get("config", body))
        save_name = body.get("save_as")
        df = rt.datasets.load_dataframe(ds_id)
        out_df, report = run_preprocessing(df, cfg)
        payload: dict[str, Any] = {"report": report}
        if save_name:
            saved = rt.datasets.register_dataframe(
                project_id=parent.project_id,
                name=str(save_name),
                df=out_df,
                original_filename=f"preprocessed_from_{parent.name}",
                source_format="processed",
                stage="processed",
                text_field=parent.text_field,
                doc_id_field=parent.doc_id_field,
                sender_field=parent.sender_field,
                timestamp_field=parent.timestamp_field,
                raw_relative_path=parent.raw_relative_path,
                target_subdir="data/processed",
                parent_dataset_id=parent.id,
                processing_meta=report["config"],
            )
            payload["dataset"] = saved.model_dump()
        return JSONResponse(payload, status_code=201 if save_name else 200)
    except (ValidationError, ValueError) as exc:
        return _err(str(exc), 400)


async def dataset_lineage(request: Request) -> JSONResponse:
    rt = _rt(request)
    ds_id = request.path_params["dataset_id"]
    chain = rt.datasets.get_lineage(ds_id)
    if not chain:
        return _err("Dataset not found", 404)
    return JSONResponse([d.model_dump() for d in chain])


async def experiment_catalog_route(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "categories": list(CATEGORIES),
            "items": [
                {
                    "id": t.id,
                    "category": t.category,
                    "title": t.title,
                    "summary": t.summary,
                    "filename": t.filename,
                    "requires": list(t.requires),
                    "available": t.is_available()[0],
                    "missing": t.is_available()[1],
                }
                for t in CATALOG
            ],
        }
    )


async def save_subset(request: Request) -> JSONResponse:
    rt = _rt(request)
    ds_id = request.path_params["dataset_id"]
    try:
        body = SaveSubsetRequest.model_validate(await request.json())
        ds = rt.datasets.save_filtered_subset(ds_id, body.name, body.filter)
        return JSONResponse(ds.model_dump(), status_code=201)
    except KeyError as exc:
        return _err(str(exc), 404)
    except (ValidationError, ValueError) as exc:
        return _err(str(exc), 400)


async def kernel_status(request: Request) -> JSONResponse:
    rt = _rt(request)
    pid = request.path_params["project_id"]
    try:
        return JSONResponse(rt.kernels.status(pid).model_dump())
    except KeyError as exc:
        return _err(str(exc), 404)


async def kernel_start(request: Request) -> JSONResponse:
    rt = _rt(request)
    pid = request.path_params["project_id"]
    try:
        status = await asyncio.to_thread(rt.kernels.start, pid)
        return JSONResponse(status.model_dump())
    except KeyError as exc:
        return _err(str(exc), 404)


async def kernel_restart(request: Request) -> JSONResponse:
    rt = _rt(request)
    pid = request.path_params["project_id"]
    try:
        status = await asyncio.to_thread(rt.kernels.restart, pid)
        return JSONResponse(status.model_dump())
    except KeyError as exc:
        return _err(str(exc), 404)


async def kernel_interrupt(request: Request) -> JSONResponse:
    rt = _rt(request)
    pid = request.path_params["project_id"]
    rt.kernels.interrupt(pid)
    return JSONResponse({"interrupted": True})


async def kernel_execute(request: Request) -> JSONResponse:
    rt = _rt(request)
    pid = request.path_params["project_id"]
    try:
        body = ExecuteRequest.model_validate(await request.json())
        result = await asyncio.to_thread(rt.kernels.execute, pid, body.code, body.timeout)
        return JSONResponse(result.model_dump())
    except KeyError as exc:
        return _err(str(exc), 404)
    except ValidationError as exc:
        return _err(str(exc), 422)


async def kernel_vars(request: Request) -> JSONResponse:
    rt = _rt(request)
    pid = request.path_params["project_id"]
    return JSONResponse(await asyncio.to_thread(rt.kernels.inspect_variables, pid))


async def kernel_ws(websocket: WebSocket) -> None:
    """Streaming WebSocket endpoint for low-latency IOPub execution output."""
    await websocket.accept()
    rt: TextLabRuntime = websocket.app.state.runtime
    pid = websocket.path_params["project_id"]
    loop = asyncio.get_running_loop()

    try:
        while True:
            raw = await websocket.receive_json()
            code = str(raw.get("code", ""))
            timeout = float(raw.get("timeout", rt.settings.default_execution_timeout))
            if not code.strip():
                await websocket.send_json({"type": "error", "error": "Empty code payload."})
                continue

            def _emit(item: OutputItem) -> None:
                asyncio.run_coroutine_threadsafe(
                    websocket.send_json({"type": "output", "item": item.model_dump()}),
                    loop,
                )

            result = await asyncio.to_thread(rt.kernels.execute, pid, code, timeout, _emit)
            await websocket.send_json({"type": "done", "result": result.model_dump()})
    except WebSocketDisconnect:
        return
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "error": str(exc)})
        except Exception:
            pass


async def list_experiments(request: Request) -> JSONResponse:
    rt = _rt(request)
    pid = request.path_params["project_id"]
    if rt.projects.get_project(pid) is None:
        return _err("Project not found", 404)
    return JSONResponse([e.model_dump() for e in rt.experiments.list_experiments(pid)])


async def create_experiment(request: Request) -> JSONResponse:
    rt = _rt(request)
    pid = request.path_params["project_id"]
    try:
        payload = ExperimentCreate.model_validate(await request.json())
        exp = rt.experiments.create_experiment(pid, payload)
        return JSONResponse(exp.model_dump(), status_code=201)
    except KeyError as exc:
        return _err(str(exc), 404)
    except ValidationError as exc:
        return _err(str(exc), 422)


async def list_files(request: Request) -> JSONResponse:
    rt = _rt(request)
    pid = request.path_params["project_id"]
    rel_dir = request.query_params.get("path", ".")
    try:
        entries = rt.files.list_dir(pid, rel_dir)
        return JSONResponse([e.model_dump() for e in entries])
    except KeyError as exc:
        return _err(str(exc), 404)
    except (PathSecurityError, ValueError) as exc:
        return _err(str(exc), 400)


async def get_templates_route(request: Request) -> JSONResponse:
    name = request.query_params.get("name")
    if name:
        try:
            return JSONResponse({"name": name, "content": get_template(name)})
        except KeyError as exc:
            return _err(str(exc), 404)
    return JSONResponse({"templates": list_templates()})


def build_routes() -> list[Any]:
    return [
        Route("/api/health", health, methods=["GET"]),
        Route("/api/templates", get_templates_route, methods=["GET"]),
        Route("/api/catalog", experiment_catalog_route, methods=["GET"]),
        Route("/api/projects", list_projects, methods=["GET"]),
        Route("/api/projects", create_project, methods=["POST"]),
        Route("/api/projects/{project_id}", get_project, methods=["GET"]),
        Route("/api/projects/{project_id}", delete_project, methods=["DELETE"]),
        Route("/api/projects/{project_id}/datasets", list_datasets, methods=["GET"]),
        Route("/api/projects/{project_id}/datasets/inspect-zip", inspect_zip, methods=["POST"]),
        Route("/api/projects/{project_id}/datasets/extract", extract_zip, methods=["POST"]),
        Route("/api/datasets/{dataset_id}/stats", get_dataset_stats, methods=["GET"]),
        Route("/api/datasets/{dataset_id}/preview", preview_dataset, methods=["GET"]),
        Route("/api/datasets/{dataset_id}/lineage", dataset_lineage, methods=["GET"]),
        Route("/api/datasets/{dataset_id}/intelligence", dataset_intelligence, methods=["GET"]),
        Route("/api/datasets/{dataset_id}/filter", filter_dataset, methods=["POST"]),
        Route("/api/datasets/{dataset_id}/subset", save_subset, methods=["POST"]),
        Route("/api/datasets/{dataset_id}/preprocess", preprocess_dataset, methods=["POST"]),
        Route("/api/projects/{project_id}/kernel/status", kernel_status, methods=["GET"]),
        Route("/api/projects/{project_id}/kernel/start", kernel_start, methods=["POST"]),
        Route("/api/projects/{project_id}/kernel/restart", kernel_restart, methods=["POST"]),
        Route("/api/projects/{project_id}/kernel/interrupt", kernel_interrupt, methods=["POST"]),
        Route("/api/projects/{project_id}/kernel/execute", kernel_execute, methods=["POST"]),
        Route("/api/projects/{project_id}/kernel/variables", kernel_vars, methods=["GET"]),
        Route("/api/projects/{project_id}/experiments", list_experiments, methods=["GET"]),
        Route("/api/projects/{project_id}/experiments", create_experiment, methods=["POST"]),
        Route("/api/projects/{project_id}/files", list_files, methods=["GET"]),
        WebSocketRoute("/ws/kernel/{project_id}", kernel_ws),
    ]
