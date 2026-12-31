"""Workspace File Manager view confined strictly to the active project directory."""
from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st

from backend.app.services.runtime import TextLabRuntime


def render_files(rt: TextLabRuntime, project_id: str) -> None:
    st.markdown(
        """
        <div class="tl-header">
            <div>
                <h3 style="margin:0;">Workspace File Manager</h3>
                <span class="tl-muted">Browse, preview, download, and manage files strictly inside the active project directory</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    state_key = f"file_cwd_{project_id}"
    cwd = st.session_state.get(state_key, ".")
    nav1, nav2 = st.columns([3, 1])
    nav1.markdown(f"**Current directory:** `{cwd}`")
    if cwd not in ("", ".") and nav2.button("⬆ Up One Level", use_container_width=True):
        parent = "/".join(cwd.split("/")[:-1]) or "."
        st.session_state[state_key] = parent
        st.rerun()

    entries = rt.files.list_dir(project_id, cwd)
    if not entries:
        st.info("This directory is empty.")
        return

    rows = [
        {
            "Type": "DIR" if e.is_dir else "FILE",
            "Name": e.name,
            "Size (B)": "—" if e.is_dir else f"{e.size_bytes:,}",
            "Modified": e.modified_at,
            "Path": e.relative_path,
        }
        for e in entries
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    dirs = [e.relative_path for e in entries if e.is_dir]
    files = [e for e in entries if not e.is_dir]

    c1, c2 = st.columns(2)
    with c1:
        if dirs:
            picked_dir = st.selectbox("Open folder", dirs, key=f"open_dir_{project_id}")
            if st.button("Enter Folder"):
                st.session_state[state_key] = picked_dir
                st.rerun()
    with c2:
        if files:
            fmap = {f.relative_path: f for f in files}
            picked_file = st.selectbox("Inspect / download file", list(fmap.keys()), key=f"pick_file_{project_id}")
            fe = fmap[picked_file]
            try:
                raw = rt.files.read_bytes(project_id, fe.relative_path)
                st.download_button("Download File", data=raw, file_name=fe.name, key=f"dl_{fe.relative_path}")
                if fe.extension in (".png", ".jpg", ".jpeg"):
                    st.image(BytesIO(raw), caption=fe.name)
                elif fe.extension in (".csv", ".tsv"):
                    sep = "\t" if fe.extension == ".tsv" else ","
                    st.dataframe(pd.read_csv(BytesIO(raw), sep=sep, nrows=50), use_container_width=True)
                elif fe.extension in (".py", ".txt", ".md", ".json", ".jsonl", ".log"):
                    text = raw[:200_000].decode("utf-8", errors="replace")
                    lang = "python" if fe.extension == ".py" else ("json" if fe.extension in (".json", ".jsonl") else "text")
                    st.code(text, language=lang)
            except Exception as exc:
                st.error(f"Preview error: {exc}")

            if st.button("Delete File", key=f"del_file_{project_id}"):
                rt.files.delete_file(project_id, fe.relative_path)
                st.success(f"Deleted `{fe.relative_path}`")
                st.rerun()
