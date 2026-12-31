"""Stage 5 — Categorized NLP Experimentation Catalog linking directly to editable Python code."""
from __future__ import annotations

import streamlit as st

from backend.app.experiments.catalog import CATEGORIES, list_by_category
from backend.app.services.runtime import TextLabRuntime
from frontend.components import (
    get_active_dataset,
    render_dataset_context,
    render_empty_state,
    render_next_stage_bar,
    render_stage_header,
)
from frontend.state import open_code_in_lab


def render_experiment_stage(rt: TextLabRuntime, project_id: str) -> None:
    render_stage_header(
        "Stage 5 of 6",
        "NLP Experimentation",
        "Choose a technique category to inspect and launch fully editable Python code targeting the active dataset. "
        "Nothing is hidden behind opaque black-box buttons.",
    )

    ds = get_active_dataset(rt, project_id)
    if ds is None:
        render_empty_state(
            "No dataset selected",
            "Import a dataset in Stage 1 to generate runnable NLP scripts.",
            cta_label="Go to Stage 1: Import",
            target_stage="import",
        )
        return

    render_dataset_context(rt, ds)

    grouped = list_by_category()
    selected_cat = st.selectbox("Experiment category", list(CATEGORIES), key="exp_cat_sel")
    items = grouped.get(selected_cat, [])

    st.markdown('<div class="tl-divider"></div>', unsafe_allow_html=True)

    for tpl in items:
        available, missing = tpl.is_available()
        c_info, c_btn = st.columns([3.5, 1.3], vertical_alignment="center")
        with c_info:
            status_note = "" if available else f" · _requires `{', '.join(missing)}`_"
            st.markdown(f"**{tpl.title}**{status_note}")
            st.caption(tpl.summary)
        with c_btn:
            if st.button(
                "Open in Python Lab",
                key=f"open_tpl_{tpl.id}",
                type="primary" if available else "secondary",
                use_container_width=True,
            ):
                code = tpl.code_template.replace("{dataset_path}", ds.relative_path)
                open_code_in_lab(project_id, tpl.filename, code, script_path=f"scripts/{tpl.filename}")
                st.rerun()

        with st.expander(f"Preview code — {tpl.filename}"):
            st.code(tpl.code_template.replace("{dataset_path}", ds.relative_path), language="python")

    render_next_stage_bar(
        "Open Advanced Python Lab →",
        "lab",
        secondary_label="← Back to Preprocessing",
        secondary_stage="preprocess",
    )
