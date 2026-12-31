"""Experiment Manager view: create, browse history, inspect env hashes, and compare runs."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from backend.app.models.schemas import ExperimentCreate
from backend.app.services.runtime import TextLabRuntime


def render_experiments(rt: TextLabRuntime, project_id: str) -> None:
    st.markdown(
        """
        <div class="tl-header">
            <div>
                <h3 style="margin:0;">Experiment Manager</h3>
                <span class="tl-muted">Track experiments, dataset & script SHA-256 hashes, Python environments, and compare outputs</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    datasets = rt.datasets.list_datasets(project_id)
    scripts = rt.files.list_scripts(project_id)

    with st.expander("Create Experiment Record", expanded=False):
        with st.form(f"create_exp_form_{project_id}"):
            c1, c2 = st.columns(2)
            name = c1.text_input("Experiment name", placeholder="e.g. tfidf_baseline_v1")
            status = c2.selectbox("Status", ["completed", "draft", "failed", "archived"])
            description = st.text_area("Description / Notes", height=80)
            c3, c4 = st.columns(2)
            ds_opts = {"(None)": None, **{f"{d.name} ({d.num_documents} docs)": d.id for d in datasets}}
            ds_label = c3.selectbox("Dataset", list(ds_opts.keys()))
            script_path = c4.selectbox("Script", [""] + scripts)
            metrics_raw = st.text_input("Metrics JSON (optional)", value="{}")
            stdout_note = st.text_area("Saved output summary (optional)", height=80)
            submitted = st.form_submit_button("Save Experiment", type="primary")
            if submitted:
                if not name.strip():
                    st.error("Experiment name is required.")
                else:
                    try:
                        metrics = json.loads(metrics_raw or "{}")
                        if not isinstance(metrics, dict):
                            raise ValueError("Metrics JSON must be an object.")
                        exp = rt.experiments.create_experiment(
                            project_id,
                            ExperimentCreate(
                                name=name.strip(),
                                description=description,
                                dataset_id=ds_opts[ds_label],
                                script_path=script_path,
                                status=status,
                                stdout=stdout_note,
                                metrics=metrics,
                            ),
                        )
                        st.success(f"Saved experiment **{exp.name}** (`{exp.id}`).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Invalid input: {exc}")

    exps = rt.experiments.list_experiments(project_id)
    if not exps:
        st.info("No experiments recorded yet. Run code in **Code Lab** and click *Save this run as an Experiment*, or create one above.")
        return

    table_rows = [
        {
            "ID": e.id,
            "Name": e.name,
            "Status": e.status,
            "Script": e.script_path or "—",
            "Dataset ID": e.dataset_id or "—",
            "Duration (ms)": round(e.duration_ms, 1),
            "Dataset Hash": e.dataset_sha256[:10] if e.dataset_sha256 else "—",
            "Script Hash": e.script_sha256[:10] if e.script_sha256 else "—",
            "Created": e.created_at,
        }
        for e in exps
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    # Compare two experiments side-by-side
    st.markdown("#### Compare Experiments")
    exp_map = {f"{e.name} ({e.id})": e for e in exps}
    labels = list(exp_map.keys())
    cc1, cc2 = st.columns(2)
    left_key = cc1.selectbox("Experiment A", labels, index=0, key=f"cmp_a_{project_id}")
    right_key = cc2.selectbox("Experiment B", labels, index=min(1, len(labels) - 1), key=f"cmp_b_{project_id}")

    for col, key in ((cc1, left_key), (cc2, right_key)):
        e = exp_map[key]
        with col:
            st.markdown(f"**{e.name}** · `{e.status}` · `{e.duration_ms:.1f} ms`")
            if e.description:
                st.caption(e.description)
            st.markdown(f"Script: `{e.script_path or '—'}` (hash `{e.script_sha256[:12] or '—'}`)")
            st.markdown(f"Dataset SHA-256: `{e.dataset_sha256[:12] or '—'}`")
            if e.metrics:
                st.json(e.metrics)
            if e.stdout:
                st.code(e.stdout, language="text")
            if e.error_text:
                st.error(e.error_text)
            with st.expander("Recorded Python Environment"):
                st.json(e.env)

    # Delete option
    with st.expander("Manage / Delete Experiment"):
        del_key = st.selectbox("Select experiment to delete", labels, key=f"del_exp_{project_id}")
        if st.button("Delete Selected Experiment"):
            rt.experiments.delete_experiment(exp_map[del_key].id)
            st.success("Deleted experiment.")
            st.rerun()
