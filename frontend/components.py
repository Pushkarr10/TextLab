"""Shared minimalist UI components for workflow headers, lineage strip & empty states."""
from __future__ import annotations

import streamlit as st

from backend.app.models.schemas import DatasetOut
from backend.app.services.runtime import TextLabRuntime


def render_stage_header(step_label: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div>
            <div class="tl-step-kicker">{step_label}</div>
            <h1 class="tl-page-title">{title}</h1>
            <p class="tl-page-desc">{description}</p>
        </div>
        <div class="tl-divider"></div>
        """,
        unsafe_allow_html=True,
    )


def render_dataset_context(rt: TextLabRuntime, ds: DatasetOut) -> None:
    """Compact hairline bar showing active dataset stage, version, lineage & metadata coverage."""
    lineage = rt.datasets.get_lineage(ds.id)
    chain_txt = " → ".join(f"{d.name} (v{d.version})" for d in lineage)
    meta = ds.metadata_summary
    extras = [f"{ds.num_documents:,} records"]
    if meta.has_sender:
        extras.append(f"{meta.participant_count} participants")
    if meta.has_timestamp and meta.date_min and meta.date_max:
        extras.append(f"{meta.date_min[:10]} to {meta.date_max[:10]}")
    extras.append(f"<code>{ds.relative_path}</code>")

    stage_cls = f"tl-stage-{ds.stage}"
    st.markdown(
        f"""
        <div class="tl-context-bar">
            <span class="tl-stage-tag {stage_cls}">{ds.stage} · v{ds.version}</span>
            <span class="tl-context-name">{ds.name}</span>
            <span>·</span>
            <span>{" · ".join(extras)}</span>
            <span style="margin-left:auto; font-size:0.74rem;">Lineage: {chain_txt}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, body: str, cta_label: str | None = None, target_stage: str | None = None) -> None:
    st.markdown(
        f"""
        <div class="tl-empty">
            <div class="tl-empty-title">{title}</div>
            <div>{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if cta_label and target_stage:
        _, mid, _ = st.columns([1.4, 1.0, 1.4])
        if mid.button(cta_label, type="primary", use_container_width=True):
            st.session_state["active_stage"] = target_stage
            st.rerun()


def render_next_stage_bar(label: str, target_stage: str, secondary_label: str | None = None, secondary_stage: str | None = None) -> None:
    st.markdown('<div class="tl-divider"></div>', unsafe_allow_html=True)
    if secondary_label and secondary_stage:
        c1, _, c2 = st.columns([1.3, 1.8, 1.3])
        if c1.button(secondary_label, use_container_width=True):
            st.session_state["active_stage"] = secondary_stage
            st.rerun()
        if c2.button(label, type="primary", use_container_width=True):
            st.session_state["active_stage"] = target_stage
            st.rerun()
    else:
        _, c_next = st.columns([3.0, 1.3])
        if c_next.button(label, type="primary", use_container_width=True):
            st.session_state["active_stage"] = target_stage
            st.rerun()


def get_active_dataset(rt: TextLabRuntime, project_id: str) -> DatasetOut | None:
    datasets = rt.datasets.list_datasets(project_id)
    if not datasets:
        st.session_state["active_dataset_id"] = None
        return None
    cur = st.session_state.get("active_dataset_id")
    match = next((d for d in datasets if d.id == cur), None)
    if match is None:
        match = datasets[0]
        st.session_state["active_dataset_id"] = match.id
    return match


def compute_stage_progress(rt: TextLabRuntime, project_id: str) -> dict[str, bool]:
    datasets = rt.datasets.list_datasets(project_id)
    has_raw = any(d.stage == "raw" for d in datasets) or bool(datasets)
    has_filtered = any(d.stage == "filtered" for d in datasets)
    has_processed = any(d.stage == "processed" for d in datasets)
    has_explored = bool(st.session_state.get("last_explore_dataset")) and has_raw
    has_exps = len(rt.experiments.list_experiments(project_id)) > 0
    has_logs = len(rt.kernels.list_logs(project_id, limit=1)) > 0
    return {
        "import": has_raw,
        "filter": has_filtered,
        "explore": has_explored,
        "preprocess": has_processed,
        "experiment": has_exps,
        "lab": has_logs,
    }
