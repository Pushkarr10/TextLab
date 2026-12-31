"""Stage 1 — Dataset Import: Upload → Inspect → Select → Map Schema → Register."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from backend.app.ingestion.zip_guard import ArchiveValidationError
from backend.app.services.runtime import TextLabRuntime
from frontend.components import render_next_stage_bar, render_stage_header


def render_import_stage(rt: TextLabRuntime, project_id: str) -> None:
    render_stage_header(
        "Stage 1 of 6",
        "Dataset Import",
        "Upload a ZIP archive containing TXT, CSV, TSV, JSON, or JSONL files. "
        "Archives are validated before extraction and raw files are preserved untouched.",
    )

    uploaded = st.file_uploader(
        "Upload ZIP archive",
        type=["zip"],
        key=f"zip_uploader_{project_id}",
        help="Path traversal, symlinks, encrypted files, and ZIP bombs are automatically blocked.",
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        if st.button("Inspect Archive", type="primary"):
            try:
                inspection = rt.ingestion.inspect_zip(raw_bytes, uploaded.name)
                st.session_state["pending_ingestion"] = {
                    "project_id": project_id,
                    "archive_name": uploaded.name,
                    "archive_bytes": raw_bytes,
                    "inspection": inspection.model_dump(),
                }
                st.session_state["extracted_batch"] = None
            except ArchiveValidationError as exc:
                st.error(f"Archive rejected: {exc}")

    # Step 2: Inspect & Select files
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
            display_df = pd.DataFrame(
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
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            supported_paths = [e["member_path"] for e in entries if e["supported"]]
            selected = st.multiselect(
                "Select files to extract",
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
                st.success(f"Extracted {len(batch['extracted_files'])} file(s). Raw archive preserved at `{batch['raw_archive_rel']}`.")
        else:
            st.warning("No valid entries were found in this archive.")

    # Step 3: Schema Mapping (text, id, sender, timestamp)
    batch = st.session_state.get("extracted_batch")
    if batch and batch.get("project_id") == project_id:
        st.markdown('<div class="tl-divider"></div>', unsafe_allow_html=True)
        st.markdown("#### Map Schema & Register Dataset")

        for err in batch.get("errors", []):
            st.error(err)

        files = batch.get("extracted_files", [])
        if not files:
            st.warning("No extracted files available.")
            return

        all_fields: list[str] = []
        formats: set[str] = set()
        sug_text = sug_id = sug_sender = sug_ts = None
        for f in files:
            formats.add(f["format"])
            for field in f.get("fields", []):
                if field not in all_fields:
                    all_fields.append(field)
            sug_text = sug_text or f.get("suggested_text")
            sug_id = sug_id or f.get("suggested_id")
            sug_sender = sug_sender or f.get("suggested_sender")
            sug_ts = sug_ts or f.get("suggested_timestamp")

        with st.expander("Preview extracted sample rows", expanded=True):
            for f in files[:4]:
                st.caption(f"**{f['filename']}** · {f['format'].upper()} · fields: {', '.join(f['fields']) or 'none'}")
                for pe in f.get("errors", []):
                    st.error(pe)
                if f.get("sample"):
                    st.dataframe(pd.DataFrame(f["sample"]), use_container_width=True, hide_index=True)

        default_name = Path(batch["archive_name"]).stem
        ds_name = st.text_input("Dataset name", value=default_name)

        text_opts = all_fields or ["text"]
        opt_with_none = ["(None)"] + all_fields

        def _idx(options: list[str], val: str | None) -> int:
            return options.index(val) if val in options else 0

        c1, c2 = st.columns(2)
        text_field = c1.selectbox("Text field *", options=text_opts, index=_idx(text_opts, sug_text))
        id_choice = c2.selectbox("Document ID field (optional)", options=opt_with_none, index=_idx(opt_with_none, sug_id if sug_id != text_field else None))

        c3, c4 = st.columns(2)
        sender_choice = c3.selectbox(
            "Sender / participant field (optional)",
            options=opt_with_none,
            index=_idx(opt_with_none, sug_sender if sug_sender != text_field else None),
            help="Enables participant filtering and conversational analytics in Stages 2–3.",
        )
        ts_choice = c4.selectbox(
            "Timestamp field (optional)",
            options=opt_with_none,
            index=_idx(opt_with_none, sug_ts if sug_ts != text_field else None),
            help="Enables date filtering and temporal analytics in Stages 2–3.",
        )

        txt_line_mode = False
        if "txt" in formats:
            txt_line_mode = st.checkbox("TXT files: split into one document per line", value=False)

        if st.button("Register Dataset", type="primary"):
            try:
                with st.spinner("Parsing and registering dataset..."):
                    ds, parse_errors = rt.ingestion.register_from_extracted(
                        project_id=project_id,
                        dataset_name=ds_name.strip() or default_name,
                        original_filename=batch["archive_name"],
                        raw_archive_rel=batch["raw_archive_rel"],
                        extracted_rel_paths=[f["relative_path"] for f in files],
                        text_field=text_field,
                        doc_id_field=None if id_choice == "(None)" else id_choice,
                        sender_field=None if sender_choice == "(None)" else sender_choice,
                        timestamp_field=None if ts_choice == "(None)" else ts_choice,
                        txt_line_mode=txt_line_mode,
                    )
                st.session_state["active_dataset_id"] = ds.id
                st.session_state["pending_ingestion"] = None
                st.session_state["extracted_batch"] = None
                st.success(f"Registered **{ds.name}** (v{ds.version}) with **{ds.num_documents:,}** records.")
                if ds.metadata_summary.invalid_timestamps > 0:
                    st.warning(
                        f"{ds.metadata_summary.invalid_timestamps:,} timestamp value(s) could not be parsed and were preserved as missing."
                    )
                for pe in parse_errors[:10]:
                    st.warning(pe)
                st.rerun()
            except Exception as exc:
                st.error(f"Registration failed: {exc}")

    # Existing project datasets summary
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
                "Path": d.relative_path,
            }
            for d in datasets
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        render_next_stage_bar("Continue to Filtering →", "filter")
