"""Stage 1 — Raw TXT & Archive Import with live conversational parsing preview."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from backend.app.ingestion.txt_parser import PARSER_PROFILES, parse_raw_text
from backend.app.ingestion.zip_guard import ArchiveValidationError
from backend.app.services.runtime import TextLabRuntime
from frontend.components import render_next_stage_bar, render_stage_header


def _render_raw_txt_parser_flow(
    rt: TextLabRuntime,
    project_id: str,
    raw_bytes: bytes,
    source_name: str,
    raw_archive_bytes: bytes | None = None,
    raw_archive_name: str | None = None,
) -> None:
    """Interactive raw-text parsing preview and one-step conversion to structured dataset."""
    st.markdown(f"#### Raw Text Parsing — `{source_name}`")
    pc1, pc2, pc3 = st.columns([2.0, 1.2, 1.0])
    profile_keys = list(PARSER_PROFILES.keys())
    profile = pc1.selectbox(
        "Parser profile",
        options=profile_keys,
        format_func=lambda k: PARSER_PROFILES[k],
        index=0,
        key=f"txt_prof_{project_id}_{source_name}",
    )
    date_order = pc2.selectbox(
        "Date order",
        options=["auto", "mdy", "dmy"],
        format_func=lambda d: {"auto": "Auto-detect", "mdy": "M/D/YY (US)", "dmy": "D/M/YY (DMY)"}[d],
        index=0,
        key=f"txt_date_{project_id}_{source_name}",
    )
    encoding = pc3.selectbox(
        "Encoding",
        options=["auto", "utf-8", "utf-8-sig", "latin-1", "cp1252"],
        index=0,
        key=f"txt_enc_{project_id}_{source_name}",
    )

    with st.spinner("Inspecting & parsing raw text..."):
        parsed = parse_raw_text(
            raw_bytes,
            source_file=source_name,
            profile=profile,  # type: ignore[arg-type]
            date_order=date_order,  # type: ignore[arg-type]
            encoding=encoding,
        )

    st.caption(
        f"Detected profile: **`{parsed.detected_profile}`** · "
        f"Encoding: **`{parsed.encoding}`** · "
        f"Timestamp format: **`{parsed.timestamp_format_label}`** · "
        f"Participants: **{', '.join(parsed.participants) if parsed.participants else 'none detected'}**"
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Total records", f"{parsed.total_records:,}")
    m2.metric("Messages", f"{parsed.message_count:,}")
    m3.metric("Calls", f"{parsed.call_count:,}")
    m4.metric("System / Deleted", f"{parsed.system_count + parsed.deleted_count:,}")
    m5.metric("Media", f"{parsed.media_count:,}")
    m6.metric("Multiline / Unparsed", f"{parsed.multiline_count:,} / {parsed.unparsed_count:,}")

    if parsed.warnings:
        with st.expander(f"Parsing warnings ({len(parsed.warnings)})", expanded=False):
            for w in parsed.warnings[:25]:
                st.warning(w)

    ptab_parsed, ptab_raw = st.tabs(["Parsed Records Preview", "Original Raw Text Preview"])
    with ptab_parsed:
        preview_cols = [
            c for c in ["message_id", "timestamp", "sender", "record_type", "text", "source_line_start", "source_line_end", "parsing_status"]
            if c in parsed.df.columns
        ]
        st.dataframe(parsed.df[preview_cols].head(50), use_container_width=True, hide_index=True, height=300)
    with ptab_raw:
        st.code("\n".join(parsed.raw_preview), language="text")

    default_name = Path(raw_archive_name or source_name).stem
    dc1, dc2 = st.columns([2.6, 1.3])
    ds_name = dc1.text_input("Dataset name", value=default_name, key=f"txt_dsname_{project_id}_{source_name}")
    if dc2.button("Convert & Register Dataset", type="primary", use_container_width=True):
        with st.spinner("Saving untouched raw source, JSONL records, and registering dataset..."):
            ds, _ = rt.ingestion.register_raw_text_dataset(
                project_id=project_id,
                dataset_name=ds_name.strip() or default_name,
                raw_bytes=raw_bytes,
                source_filename=source_name,
                profile=profile,  # type: ignore[arg-type]
                date_order=date_order,  # type: ignore[arg-type]
                encoding=encoding,
                raw_archive_bytes=raw_archive_bytes,
                raw_archive_name=raw_archive_name,
            )
        st.session_state["active_dataset_id"] = ds.id
        st.session_state["pending_ingestion"] = None
        st.session_state["extracted_batch"] = None
        st.success(
            f"Converted & registered **{ds.name}** (v{ds.version}, **{ds.num_documents:,}** records). "
            f"Original file preserved in `{ds.raw_relative_path}`."
        )
        st.rerun()


def render_import_stage(rt: TextLabRuntime, project_id: str) -> None:
    render_stage_header(
        "Stage 1 of 6",
        "Dataset Import",
        "Upload a raw conversational TXT file directly or a ZIP archive containing TXT, CSV, TSV, JSON, or JSONL files. "
        "Raw text is parsed into normalized structured records in this step while keeping the original file untouched.",
    )

    uploaded = st.file_uploader(
        "Upload raw TXT file or ZIP archive",
        type=["txt", "zip"],
        key=f"uploader_{project_id}",
        help="No CSV conversion required. Upload WhatsApp/chat TXT exports or ZIP archives directly.",
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        fname = uploaded.name
        if fname.lower().endswith(".txt"):
            _render_raw_txt_parser_flow(rt, project_id, raw_bytes, fname)
        else:
            # ZIP upload: auto-inspect immediately when a new ZIP arrives
            pending = st.session_state.get("pending_ingestion")
            if not pending or pending.get("archive_name") != fname or pending.get("archive_size") != len(raw_bytes) or pending.get("project_id") != project_id:
                try:
                    inspection = rt.ingestion.inspect_zip(raw_bytes, fname)
                    st.session_state["pending_ingestion"] = {
                        "project_id": project_id,
                        "archive_name": fname,
                        "archive_size": len(raw_bytes),
                        "archive_bytes": raw_bytes,
                        "inspection": inspection.model_dump(),
                    }
                    st.session_state["extracted_batch"] = None
                except ArchiveValidationError as exc:
                    st.error(f"Archive rejected: {exc}")
                    st.session_state["pending_ingestion"] = None

    pending = st.session_state.get("pending_ingestion")
    if pending and pending.get("project_id") == project_id:
        insp = pending["inspection"]
        st.markdown(f"#### Archive contents — `{insp['archive_name']}`")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Files found", insp["total_entries"])
        m2.metric("Supported", insp["supported_entries"])
        m3.metric("Compressed", f"{insp['total_compressed_bytes'] / 1024:.1f} KB")
        m4.metric("Uncompressed", f"{insp['total_uncompressed_bytes'] / 1024:.1f} KB")

        if insp["rejected_entries"]:
            with st.expander(f"Blocked entries ({len(insp['rejected_entries'])})"):
                for item in insp["rejected_entries"]:
                    st.warning(item)
        for err in insp["errors"]:
            st.error(err)

        entries = insp["entries"]
        if entries:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "File": e["member_path"],
                            "Format": e["format"].upper(),
                            "Size (KB)": round(e["uncompressed_size"] / 1024, 2),
                            "Supported": "Yes" if e["supported"] else "No",
                            "Note": e["warning"],
                        }
                        for e in entries
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

            supported_entries = [e for e in entries if e["supported"]]
            txt_entries = [e["member_path"] for e in supported_entries if e["format"] == "txt"]

            # Fast path: if ZIP contains TXT file(s), offer direct raw-text parsing right here!
            if txt_entries:
                picked_txt = st.selectbox(
                    "Select raw TXT file to parse",
                    options=txt_entries,
                    key=f"zip_txt_pick_{project_id}",
                )
                with zipfile.ZipFile(io.BytesIO(pending["archive_bytes"]), "r") as zf:
                    txt_bytes = zf.read(picked_txt)
                _render_raw_txt_parser_flow(
                    rt,
                    project_id,
                    txt_bytes,
                    Path(picked_txt).name,
                    raw_archive_bytes=pending["archive_bytes"],
                    raw_archive_name=pending["archive_name"],
                )
            else:
                supported_paths = [e["member_path"] for e in supported_entries]
                selected = st.multiselect(
                    "Select tabular/JSON files to extract",
                    options=supported_paths,
                    default=supported_paths,
                    key=f"sel_members_{project_id}",
                )
                if st.button("Extract Selected Files", type="primary", disabled=not selected):
                    with st.spinner("Extracting safely to data/raw/ ..."):
                        batch = rt.ingestion.extract_and_detect_schema(
                            project_id=project_id,
                            archive_bytes=pending["archive_bytes"],
                            archive_name=pending["archive_name"],
                            selected_members=selected,
                        )
                    batch["project_id"] = project_id
                    batch["archive_name"] = pending["archive_name"]
                    st.session_state["extracted_batch"] = batch

    # Legacy CSV/TSV/JSON/JSONL schema mapping path (kept intact)
    batch = st.session_state.get("extracted_batch")
    if batch and batch.get("project_id") == project_id:
        st.markdown('<div class="tl-divider"></div>', unsafe_allow_html=True)
        st.markdown("#### Map Structured Schema & Register")
        files = batch.get("extracted_files", [])
        if files:
            all_fields: list[str] = []
            sug_text = sug_id = sug_sender = sug_ts = None
            for f in files:
                for field in f.get("fields", []):
                    if field not in all_fields:
                        all_fields.append(field)
                sug_text = sug_text or f.get("suggested_text")
                sug_id = sug_id or f.get("suggested_id")
                sug_sender = sug_sender or f.get("suggested_sender")
                sug_ts = sug_ts or f.get("suggested_timestamp")

            text_opts = all_fields or ["text"]
            opt_none = ["(None)"] + all_fields
            _i = lambda opts, v: opts.index(v) if v in opts else 0

            ds_name = st.text_input("Dataset name", value=Path(batch["archive_name"]).stem)
            c1, c2 = st.columns(2)
            text_field = c1.selectbox("Text field *", text_opts, index=_i(text_opts, sug_text))
            id_choice = c2.selectbox("Document ID (optional)", opt_none, index=_i(opt_none, sug_id if sug_id != text_field else None))
            c3, c4 = st.columns(2)
            sender_choice = c3.selectbox("Sender field (optional)", opt_none, index=_i(opt_none, sug_sender if sug_sender != text_field else None))
            ts_choice = c4.selectbox("Timestamp field (optional)", opt_none, index=_i(opt_none, sug_ts if sug_ts != text_field else None))

            if st.button("Register Dataset", type="primary"):
                ds, _ = rt.ingestion.register_from_extracted(
                    project_id=project_id,
                    dataset_name=ds_name.strip() or Path(batch["archive_name"]).stem,
                    original_filename=batch["archive_name"],
                    raw_archive_rel=batch["raw_archive_rel"],
                    extracted_rel_paths=[f["relative_path"] for f in files],
                    text_field=text_field,
                    doc_id_field=None if id_choice == "(None)" else id_choice,
                    sender_field=None if sender_choice == "(None)" else sender_choice,
                    timestamp_field=None if ts_choice == "(None)" else ts_choice,
                )
                st.session_state["active_dataset_id"] = ds.id
                st.session_state["pending_ingestion"] = None
                st.session_state["extracted_batch"] = None
                st.rerun()

    # Project datasets list
    datasets = rt.datasets.list_datasets(project_id)
    if datasets:
        st.markdown('<div class="tl-divider"></div>', unsafe_allow_html=True)
        st.markdown("#### Project Datasets")
        rows = [
            {
                "Name": d.name,
                "Stage": d.stage.upper(),
                "Version": f"v{d.version}",
                "Records": f"{d.num_documents:,}",
                "Sender": "Yes" if d.metadata_summary.has_sender else "—",
                "Dates": f"{d.metadata_summary.date_min[:10]} → {d.metadata_summary.date_max[:10]}"
                if d.metadata_summary.has_timestamp and d.metadata_summary.date_min and d.metadata_summary.date_max
                else "—",
                "Format": d.source_format,
            }
            for d in datasets
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        render_next_stage_bar("Continue to Filtering →", "filter")
