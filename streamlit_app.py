"""TextLab — Local NLP Experimentation Workbench (Streamlit Frontend)."""
from __future__ import annotations

import streamlit as st

from backend.app.models.schemas import ProjectCreate
from frontend.state import get_runtime, init_session_state
from frontend.styles import apply_styles
from frontend.views.experiments import render_experiments
from frontend.views.explorer import render_explorer
from frontend.views.files import render_files
from frontend.views.ingestion import render_ingestion
from frontend.views.lab import render_code_lab
from frontend.views.settings import render_settings

st.set_page_config(
    page_title="TextLab — Local NLP Workbench",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()
rt = get_runtime()
apply_styles(dark=bool(st.session_state.get("dark_theme", True)))

# ── Left Sidebar: Project Manager, Navigation & Kernel Control ──────────────
with st.sidebar:
    st.markdown(
        """
        <div style="margin-bottom:0.4rem;">
            <span style="font-size:1.35rem; font-weight:800; letter-spacing:-0.02em;">🧪 TextLab</span><br/>
            <span class="tl-muted">Local NLP Experimentation Workbench</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("**Project**")
    projects = rt.projects.list_projects()
    proj_map = {p.name: p for p in projects}

    active_pid = st.session_state.get("active_project_id")
    if projects:
        idx = 0
        if active_pid:
            for i, p in enumerate(projects):
                if p.id == active_pid:
                    idx = i
                    break
        chosen_name = st.selectbox(
            "Active project",
            options=list(proj_map.keys()),
            index=idx,
            label_visibility="collapsed",
        )
        active_project = proj_map[chosen_name]
        st.session_state["active_project_id"] = active_project.id
    else:
        active_project = None
        st.caption("No projects yet. Create one below.")

    with st.expander("+ Create New Project", expanded=active_project is None):
        with st.form("sidebar_new_project", clear_on_submit=True):
            p_name = st.text_input("Project name", placeholder="e.g. news_classification")
            p_desc = st.text_input("Description", placeholder="Optional summary")
            if st.form_submit_button("Create Project", type="primary", use_container_width=True):
                try:
                    created = rt.projects.create_project(ProjectCreate(name=p_name, description=p_desc))
                    st.session_state["active_project_id"] = created.id
                    st.success(f"Created `{created.name}`")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    st.markdown("---")
    nav_options = ["Code Lab", "Ingestion", "Explorer", "Experiments", "Files", "Settings"]
    page = st.radio(
        "Workspace",
        options=nav_options,
        index=nav_options.index(st.session_state.get("active_page", "Code Lab")),
        label_visibility="collapsed",
    )
    st.session_state["active_page"] = page

    if active_project is not None:
        st.markdown("---")
        ks = rt.kernels.status(active_project.id)
        ds_count = len(rt.datasets.list_datasets(active_project.id))
        exp_count = len(rt.experiments.list_experiments(active_project.id))
        dot = "🟢" if ks.alive else "🟡"
        st.caption(f"{dot} Kernel: **{ks.state}** · In `[{ks.execution_count}]`")
        st.caption(f"Datasets: **{ds_count}** · Experiments: **{exp_count}**")

        kb1, kb2 = st.columns(2)
        if kb1.button("Start", use_container_width=True, disabled=ks.alive):
            with st.spinner("Starting kernel..."):
                rt.kernels.start(active_project.id)
            st.rerun()
        if kb2.button("Restart", use_container_width=True):
            with st.spinner("Restarting..."):
                rt.kernels.restart(active_project.id)
            st.rerun()

    st.markdown("---")
    st.caption("Local-first · Zero cloud · Low-latency ZeroMQ")

# ── Main Content Router ─────────────────────────────────────────────────────
if page == "Settings":
    render_settings(rt, active_project.id if active_project else None)
elif active_project is None:
    st.markdown("## Welcome to TextLab")
    st.write(
        "Create your first project in the left sidebar to provision an isolated workspace, "
        "import raw textual datasets from ZIP archives, and execute persistent Python NLP experiments."
    )
    c1, c2, c3 = st.columns(3)
    c1.info("**1. Local-First Data**\n\nSafe ZIP ingestion for TXT, CSV, TSV, JSON, and JSONL with untouched raw backups.")
    c2.info("**2. Persistent Kernel**\n\nIsolated IPython kernel per project over local ZeroMQ — variables stay alive across runs.")
    c3.info("**3. Zero-Lag API**\n\nDirect in-process bindings for Streamlit + optional Starlette ASGI & WebSocket API.")
elif page == "Code Lab":
    render_code_lab(rt, active_project.id)
elif page == "Ingestion":
    render_ingestion(rt, active_project.id)
elif page == "Explorer":
    render_explorer(rt, active_project.id)
elif page == "Experiments":
    render_experiments(rt, active_project.id)
elif page == "Files":
    render_files(rt, active_project.id)
