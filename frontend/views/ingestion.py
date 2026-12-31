"""Dataset Ingestion view: secure ZIP inspection, selection, extraction & schema mapping."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from backend.app.ingestion.zip_guard import ArchiveValidationError
from backend.app.services.runtime import TextLabRuntime


def render_ingestion(rt: TextLabRuntime, project_id: str) -> None:
    st.markdown(
        """
        <div class="tl-header">
            <div>
                <h3 style="margin:0;">Dataset Ingestion Pipeline</h3>
                <span class="tl-muted">ZIP Upload → Inspect → Validate → Select Files → Extract → Map Schema → Register</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "Security guards active: path traversal (`../`), drive letters, absolute paths, symlinks, "
        "encrypted entries, and ZIP bombs are automatically rejected. Original raw ZIP archives are preserved untouched."
    )

    uploaded = st.file_uploader(
        "Step 1 — Upload a ZIP archive containing TXT, CSV, TSV, JSON, or JSONL files",
        type=["zip"],
        key=f"zip_uploader_{project_id}",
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

    pending = st.session_state.get("pending_ingestion")
    if pending and pending.get("project_id") == project_id:
        insp = pending["inspection"]
        st.markdown(f"#### Step 2 — Archive Inspection: `{insp['archive_name']}`")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Inspectable Files", insp["total_entries"])
        c2.metric("Supported Formats", insp["supported_entries"])
        c3.metric("Compressed", f"{insp['total_compressed_bytes'] / 1024:.1f} KB")
        c4.metric("Uncompressed", f"{insp['total_uncompressed_bytes'] / 1024:.1f} KB")

        if insp["rejected_entries"]:
            with st.expander(f"Rejected / Skipped Entries ({len(insp['rejected_entries'])})", expanded=True):
                for r in insp["rejected_entries"]:
                    st.warning(r)

        if insp["errors"]:
            for err in insp["errors"]:
                st.error(err)

        entries = insp["entries"]
        if entries:
            st.dataframe(pd.DataFrame(entries), use_container_width=True, hide_index=True)
            supported_paths = [e["member_path"] for e in entries if e["supported"]]
            selected = st.multiselect(
                "Select supported files to extract",
                options=supported_paths,
                default=supported_paths,
                key=f"sel_members_{project_id}",
            )
            if st.button("Extract Selected Files", type="primary", disabled=not selected):
                with st.spinner("Extracting safely into data/raw/ ..."):
                    batch = rt.ingestion.extract_and_detect_schema(
                        project_id=project_id,
                        archive_bytes=pending["archive_bytes"],
                        archive_name=pending["archive_name"],
                        selected_members=selected,
                    )
                batch["project_id"] = project_id
                batch["archive_name"] = pending["archive_name"]
                st.session_state["extracted_batch"] = batch
                st.success(f"Extracted {len(batch['extracted_files'])} file(s). Original ZIP saved to `{batch['raw_archive_rel']}`.")
        else:
            st.warning("No valid entries available for extraction.")

    batch = st.session_state.get("extracted_batch")
    if batch and batch.get("project_id") == project_id:
        st.markdown("#### Step 3 — Schema Mapping, Preview & Registration")
        if batch.get("errors"):
            for err in batch["errors"]:
                st.error(err)

        files = batch["extracted_files"]
        if not files:
            st.warning("No extracted files to register.")
            return

        # Gather union of detected fields across selected extracted files
        all_fields: list[str] = []
        formats: set[str] = set()
        for f in files:
            formats.add(f["format"])
            for field in f.get("fields", []):
                if field not in all_fields:
                    all_fields.append(field)

        with st.expander("Detected Schema & Sample Rows", expanded=True):
            for f in files[:5]:
                st.markdown(f"**`{f['filename']}`** (`{f['format']}` — fields: `{', '.join(f['fields']) or 'none'}`)")
                if f.get("errors"):
                    for err in f["errors"]:
                        st.error(err)
                if f.get("sample"):
                    st.dataframe(pd.DataFrame(f["sample"]), use_container_width=True, hide_index=True)

        default_name = Path(batch["archive_name"]).stem
        ds_name = st.text_input("Dataset name", value=default_name)

        sc1, sc2, sc3 = st.columns(3)
        text_field = sc1.selectbox("Text column / field", options=all_fields or ["text"])
        doc_id_opts = ["(Auto-generate)"] + [f for f in all_fields if f != text_field]
        doc_id_choice = sc2.selectbox("Document ID field (optional)", options=doc_id_opts)
        txt_line_mode = False
        if "txt" in formats:
            txt_line_mode = sc3.checkbox("TXT: one document per line", value=False)

        if st.button("Register Dataset", type="primary"):
            try:
                ds, parse_errors = rt.ingestion.register_from_extracted(
                    project_id=project_id,
                    dataset_name=ds_name.strip() or default_name,
                    original_filename=batch["archive_name"],
                    raw_archive_rel=batch["raw_archive_rel"],
                    extracted_rel_paths=[f["relative_path"] for f in files],
                    text_field=text_field,
                    doc_id_field=None if doc_id_choice == "(Auto-generate)" else doc_id_choice,
                    txt_line_mode=txt_line_mode,
                )
                st.session_state["active_dataset_id"] = ds.id
                st.session_state["extracted_batch"] = None
                st.session_state["pending_ingestion"] = None
                st.success(
                    f"Registered dataset **{ds.name}** (`{ds.num_documents:,}` documents) → `{ds.relative_path}`"
                )
                if parse_errors:
                    with st.expander(f"Parse Warnings ({len(parse_errors)})"):
                        for pe in parse_errors:
                            st.warning(pe)
            except Exception as exc:
                st.error(f"Registration failed: {exc}")

    # Registered datasets summary table
    st.markdown("---")
    st.markdown("#### Registered Project Datasets")
    datasets = rt.datasets.list_datasets(project_id)
    if datasets:
        rows = [
            {
                "Name": d.name,
                "Format": d.source_format,
                "Documents": d.num_documents,
                "Text Field": d.text_field,
                "Relative Path": d.relative_path,
                "Created": d.created_at,
            }
            for d in datasets
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No datasets registered in this project yet.")
