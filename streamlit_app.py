"""TextLab — Guided Local NLP Research Laboratory (Streamlit Entry Point)."""
from __future__ import annotations

import streamlit as st

from backend.app.models.schemas import ProjectCreate
from frontend.components import compute_stage_progress, render_empty_state
from frontend.state import (
    UTILITY_PAGES,
    WORKFLOW_STAGES,
    get_runtime,
    init_session_state,
)
from frontend.styles import apply_styles
from frontend.views.experiment_stage import render_experiment_stage
from frontend.views.explore_stage import render_explore_stage
from frontend.views.filter_stage import render_filter_stage
from frontend.views.import_stage import render_import_stage
from frontend.views.lab_stage import render_lab_stage
from frontend.views.preprocess_stage import render_preprocess_stage
from frontend.views.saved_analyses import render_saved_analyses
from frontend.views.settings_view import render_settings_view

st.set_page_config(
    page_title="TextLab — NLP Research Laboratory",
    page_icon="T",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()
rt = get_runtime()
apply_styles(dark=bool(st.session_state.get("dark_theme", True)))

# ── Slim Navigation Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style="margin-bottom:0.2rem;">
            <div class="tl-brand">TextLab</div>
            <div class="tl-brand-sub">NLP Research Laboratory</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # Project switcher
    st.markdown('<div class="tl-section-label">Project</div>', unsafe_allow_html=True)
    projects = rt.projects.list_projects()
    proj_map = {p.name: p for p in projects}
    active_pid = st.session_state.get("active_project_id")

    if projects:
        idx = next((i for i, p in enumerate(projects) if p.id == active_pid), 0)
        picked_proj = st.selectbox(
            "Project",
            options=list(proj_map.keys()),
            index=idx,
            label_visibility="collapsed",
        )
        active_project = proj_map[picked_proj]
        if active_project.id != active_pid:
            st.session_state["active_project_id"] = active_project.id
            st.session_state["active_dataset_id"] = None
    else:
        active_project = None

    with st.expander("+ New project", expanded=active_project is None):
        with st.form("sidebar_create_proj", clear_on_submit=True):
            p_name = st.text_input("Name", placeholder="e.g. chat_study")
            p_desc = st.text_input("Description", placeholder="Optional note")
            if st.form_submit_button("Create", type="primary", use_container_width=True):
                try:
                    created = rt.projects.create_project(ProjectCreate(name=p_name, description=p_desc))
                    st.session_state["active_project_id"] = created.id
                    st.session_state["active_dataset_id"] = None
                    st.session_state["active_stage"] = "import"
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    st.markdown("---")

    # Guided 6-stage workflow rail
    st.markdown('<div class="tl-section-label">Workflow</div>', unsafe_allow_html=True)
    progress = compute_stage_progress(rt, active_project.id) if active_project else {}
    cur_stage = st.session_state.get("active_stage", "import")

    for stage_key, stage_label in WORKFLOW_STAGES:
        done = progress.get(stage_key, False)
        marker = "✓ " if done else ""
        is_active = cur_stage == stage_key
        if st.button(
            f"{marker}{stage_label}",
            key=f"nav_{stage_key}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_stage"] = stage_key
            st.rerun()

    # Compact active dataset version switcher
    if active_project:
        datasets = rt.datasets.list_datasets(active_project.id)
        if datasets:
            st.markdown("---")
            st.markdown('<div class="tl-section-label">Active Dataset</div>', unsafe_allow_html=True)
            ds_opts = {f"{d.name} (v{d.version} · {d.stage})": d.id for d in datasets}
            cur_ds_id = st.session_state.get("active_dataset_id")
            ds_ids = list(ds_opts.values())
            ds_idx = ds_ids.index(cur_ds_id) if cur_ds_id in ds_ids else 0
            picked_ds = st.selectbox(
                "Active dataset",
                options=list(ds_opts.keys()),
                index=ds_idx,
                label_visibility="collapsed",
            )
            st.session_state["active_dataset_id"] = ds_opts[picked_ds]

    st.markdown("---")
    st.markdown('<div class="tl-section-label">Workspace</div>', unsafe_allow_html=True)
    for u_key, u_label in UTILITY_PAGES:
        if st.button(
            u_label,
            key=f"nav_{u_key}",
            type="primary" if cur_stage == u_key else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_stage"] = u_key
            st.rerun()

# ── Main Canvas (single focused stage) ──────────────────────────────────────
stage = st.session_state.get("active_stage", "import")

if stage == "settings":
    render_settings_view(rt)
elif active_project is None:
    st.markdown(
        """
        <div style="max-width:640px; padding-top:2.5rem;">
            <div class="tl-step-kicker">Local-First NLP Workbench</div>
            <h1 class="tl-page-title">Welcome to TextLab</h1>
            <p class="tl-page-desc">
                Create a project in the sidebar to begin a structured six-stage workflow:
                import raw archives, filter participants and dates, inspect statistics,
                preprocess text, run transparent NLP experiments, and explore in Python.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_empty_state(
        "No project open",
        "Use '+ New project' in the left sidebar to provision an isolated local workspace.",
    )
elif stage == "import":
    render_import_stage(rt, active_project.id)
elif stage == "filter":
    render_filter_stage(rt, active_project.id)
elif stage == "explore":
    render_explore_stage(rt, active_project.id)
elif stage == "preprocess":
    render_preprocess_stage(rt, active_project.id)
elif stage == "experiment":
    render_experiment_stage(rt, active_project.id)
elif stage == "lab":
    render_lab_stage(rt, active_project.id)
elif stage == "saved":
    render_saved_analyses(rt, active_project.id)
