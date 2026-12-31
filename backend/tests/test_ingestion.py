"""Tests for ZIP security guards, format detection, parsing, and raw preservation."""
from __future__ import annotations

import io
import zipfile

import pytest

from backend.app.ingestion.parsers import detect_schema, parse_files_to_dataframe
from backend.app.ingestion.zip_guard import ArchiveValidationError, inspect_zip_bytes
from backend.app.models.schemas import ProjectCreate
from backend.tests.conftest import make_zip


def test_malformed_zip_rejected(runtime):
    with pytest.raises(ArchiveValidationError):
        runtime.ingestion.inspect_zip(b"this is not a valid zip file", "bad.zip")


def test_zip_path_traversal_and_drive_letter_blocked(runtime):
    raw = make_zip(
        {
            "../evil.txt": "escape!",
            "/etc/passwd.txt": "abs",
            "C:\\Windows\\win.ini": "drive",
            "docs/good.txt": "hello world",
        }
    )
    insp = inspect_zip_bytes(raw, "mixed.zip", runtime.settings)
    assert len(insp.entries) == 1
    assert insp.entries[0].member_path == "docs/good.txt"
    assert len(insp.rejected_entries) == 3


def test_zip_bomb_ratio_rejected(runtime):
    # Create a highly compressible payload > 1 MB
    payload = b"A" * (2 * 1024 * 1024)
    raw = make_zip({"bomb.txt": payload})
    insp = inspect_zip_bytes(raw, "bomb.zip", runtime.settings)
    assert len(insp.entries) == 0
    assert any("ZIP bomb" in r or "compression ratio" in r for r in insp.rejected_entries)


def test_unsupported_format_flagged(runtime):
    raw = make_zip({"doc.txt": "valid text", "image.png": b"\x89PNG", "notes.md": "# hi"})
    insp = runtime.ingestion.inspect_zip(raw, "formats.zip")
    assert insp.total_entries == 3
    assert insp.supported_entries == 1
    supported = [e.member_path for e in insp.entries if e.supported]
    assert supported == ["doc.txt"]


def test_txt_csv_tsv_json_jsonl_ingestion_and_raw_preserved(runtime):
    proj = runtime.projects.create_project(ProjectCreate(name="ingest_proj"))

    # TXT line mode
    txt_zip = make_zip({"a.txt": "line one\nline two\nline three"})
    ds_txt, errs = runtime.ingestion.ingest_zip_direct(
        proj.id, "txt_lines", txt_zip, "txt.zip", ["a.txt"], txt_line_mode=True
    )
    assert not errs
    assert ds_txt.num_documents == 3
    raw_dir = runtime.projects.project_root(proj.id) / "data" / "raw"
    assert list(raw_dir.rglob("txt.zip"))

    # CSV custom text & doc_id column
    csv_zip = make_zip({"data.csv": "id,body,label\n1,hello world,pos\n2,bad movie,neg\n"})
    ds_csv, errs = runtime.ingestion.ingest_zip_direct(
        proj.id, "csv_ds", csv_zip, "csv.zip", ["data.csv"], text_field="body", doc_id_field="id"
    )
    assert not errs
    assert ds_csv.num_documents == 2
    df_csv = runtime.datasets.load_dataframe(ds_csv.id)
    assert list(df_csv["text"]) == ["hello world", "bad movie"]
    assert list(df_csv["doc_id"].astype(str)) == ["1", "2"]

    # TSV
    tsv_zip = make_zip({"data.tsv": "doc\tcontent\n10\tfirst doc\n20\tsecond doc\n"})
    ds_tsv, errs = runtime.ingestion.ingest_zip_direct(
        proj.id, "tsv_ds", tsv_zip, "tsv.zip", ["data.tsv"], text_field="content", doc_id_field="doc"
    )
    assert not errs
    assert ds_tsv.num_documents == 2

    # JSON nested dot-path
    json_zip = make_zip(
        {
            "records.json": '[{"meta": {"id": "j1"}, "payload": {"body": "nested text one"}},'
            ' {"meta": {"id": "j2"}, "payload": {"body": "nested text two"}}]'
        }
    )
    ds_json, errs = runtime.ingestion.ingest_zip_direct(
        proj.id,
        "json_ds",
        json_zip,
        "json.zip",
        ["records.json"],
        text_field="payload.body",
        doc_id_field="meta.id",
    )
    assert not errs
    assert ds_json.num_documents == 2
    assert list(runtime.datasets.load_dataframe(ds_json.id)["text"]) == [
        "nested text one",
        "nested text two",
    ]

    # JSONL with one bad line reported
    jsonl_zip = make_zip(
        {"stream.jsonl": '{"text":"ok 1"}\n{broken json}\n{"text":"ok 2"}\n'}
    )
    ds_jsonl, errs = runtime.ingestion.ingest_zip_direct(
        proj.id, "jsonl_ds", jsonl_zip, "jsonl.zip", ["stream.jsonl"], text_field="text"
    )
    assert ds_jsonl.num_documents == 2
    assert len(errs) == 1


def test_detect_schema_handles_symlink_blocked(runtime):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        info = zipfile.ZipInfo("evil_link.txt")
        info.create_system = 3
        info.external_attr = (0o120777 << 16)
        zf.writestr(info, "/etc/passwd")
        zf.writestr("safe.txt", "safe content")

    insp = runtime.ingestion.inspect_zip(buf.getvalue(), "sym.zip")
    assert [e.member_path for e in insp.entries] == ["safe.txt"]
    assert any("symlink" in r for r in insp.rejected_entries)
