"""Saved Analyses — Dataset lineage, Experiment history/comparison, and Workspace files."""
from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st

from backend.app.services.runtime import TextLabRuntime
from frontend.components import render_stage_header


def render_saved_analyses(rt: TextLabRuntime, project_id: str) -> None:
    render_stage_header(
        "Archive",
        "Saved Analyses",
        "Inspect dataset lineage across workflow stages, compare recorded experiments, and browse project files.",
    )

    tab_ds, tab_exp, tab_files = st.tabs(["Dataset Versions", "Experiments", "Project Files"])

    with tab_ds:
        datasets = rt.datasets.list_datasets(project_id)
        if not datasets:
            st.caption("No datasets saved yet.")
        else:
            rows = [
                {
                    "Name": d.name,
                    "Stage": d.stage.upper(),
                    "Version": f"v{d.version}",
                    "Records": f"{d.num_documents:,}",
                    "Parent ID": d.parent_dataset_id or "—",
                    "Path": d.relative_path,
                    "SHA-256": d.sha256[:10] if d.sha256 else "—",
                    "Created": d.created_at,
                }
                for d in datasets
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            pick_map = {f"{d.name} (v{d.version} · {d.stage})": d for d in datasets}
            picked = st.selectbox("Inspect version metadata / switch active dataset", list(pick_map.keys()))
            ds = pick_map[picked]
            c1, c2 = st.columns([1.2, 2.5])
            if c1.button("Set as Active Dataset", type="primary", use_container_width=True):
                st.session_state["active_dataset_id"] = ds.id
                st.success(f"Active dataset switched to **{ds.name}**.")
            if ds.filter_meta:
                with st.expander("Recorded filter conditions"):
                    st.json(ds.filter_meta)
            if ds.processing_meta:
                with st.expander("Recorded preprocessing config"):
                    st.json(ds.processing_meta)

    with tab_exp:
        exps = rt.experiments.list_experiments(project_id)
        if not exps:
            st.caption("No experiments saved yet. Record runs from Stage 6 Python Lab.")
        else:
            rows = [
                {
                    "Name": e.name,
                    "Status": e.status,
                    "Script": e.script_path or "—",
                    "Duration (ms)": round(e.duration_ms, 1),
                    "Dataset Hash": e.dataset_sha256[:10] if e.dataset_sha256 else "—",
                    "Script Hash": e.script_sha256[:10] if e.script_sha256 else "—",
                    "Created": e.created_at,
                }
                for e in exps
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            emap = {f"{e.name} ({e.id})": e for e in exps}
            labels = list(emap.keys())
            cc1, cc2 = st.columns(2)
            a_key = cc1.selectbox("Compare A", labels, index=0)
            b_key = cc2.selectbox("Compare B", labels, index=min(1, len(labels) - 1))
            for col, k in ((cc1, a_key), (cc2, b_key)):
                e = emap[k]
                with col:
                    st.markdown(f"**{e.name}** · `{e.status}` · {e.duration_ms:.1f} ms")
                    if e.description:
                        st.caption(e.description)
                    if e.metrics:
                        st.json(e.metrics)
                    if e.stdout:
                        st.code(e.stdout, language="text")
                    if e.error_text:
                        st.error(e.error_text)

    with tab_files:
        state_key = f"file_cwd_{project_id}"
        cwd = st.session_state.get(state_key, ".")
        nc1, nc2 = st.columns([3.5, 1.0])
        nc1.caption(f"Directory: `{cwd}`")
        if cwd not in ("", ".") and nc2.button("Up"):
            st.session_state[state_key] = "/".join(cwd.split("/")[:-1]) or "."
            st.rerun()

        entries = rt.files.list_dir(project_id, cwd)
        if not entries:
            st.caption("Empty directory.")
        else:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Type": "DIR" if e.is_dir else "FILE",
                            "Name": e.name,
                            "Size (B)": "—" if e.is_dir else f"{e.size_bytes:,}",
                            "Modified": e.modified_at,
                        }
                        for e in entries
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
            dirs = [e.relative_path for e in entries if e.is_dir]
            files = [e for e in entries if not e.is_dir]
            fc1, fc2 = st.columns(2)
            with fc1:
                if dirs:
                    d_pick = st.selectbox("Open folder", dirs)
                    if st.button("Enter"):
                        st.session_state[state_key] = d_pick
                        st.rerun()
            with fc2:
                if files:
                    fmap = {f.relative_path: f for f in files}
                    f_pick = st.selectbox("Inspect file", list(fmap.keys()))
                    fe = fmap[f_pick]
                    raw = rt.files.read_bytes(project_id, fe.relative_path)
                    st.download_button("Download", data=raw, file_name=fe.name)
                    if fe.extension in (".png", ".jpg", ".jpeg"):
                        st.image(BytesIO(raw))
                    elif fe.extension in (".csv", ".tsv"):
                        st.dataframe(pd.read_csv(BytesIO(raw), sep="\t" if fe.extension == ".tsv" else ",", nrows=40), use_container_width=True)
                    elif fe.extension in (".py", ".txt", ".md", ".json", ".jsonl"):
                        st.code(raw[:150_000].decode("utf-8", errors="replace"), language="python" if fe.extension == ".py" else "text")
