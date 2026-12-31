"""Dataset Explorer: live stats, interactive Plotly charts, search/filter & subset export."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.app.datasets.stats import compute_dataset_stats
from backend.app.models.schemas import DatasetFilterRequest
from backend.app.services.runtime import TextLabRuntime
from backend.app.visualization.charts import (
    char_size_histogram,
    duplicate_breakdown_pie,
    top_words_bar,
    word_count_histogram,
    word_frequency_curve,
)


def render_explorer(rt: TextLabRuntime, project_id: str) -> None:
    st.markdown(
        """
        <div class="tl-header">
            <div>
                <h3 style="margin:0;">Dataset Explorer</h3>
                <span class="tl-muted">Real statistics, interactive visualizations, filtering & immutable subset creation</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    datasets = rt.datasets.list_datasets(project_id)
    if not datasets:
        st.info("No datasets registered yet. Upload and register a ZIP archive in **Ingestion** first.")
        return

    ds_map = {f"{d.name} ({d.num_documents:,} docs · {d.source_format})": d for d in datasets}
    selected_label = st.selectbox("Select dataset", list(ds_map.keys()), key=f"exp_ds_{project_id}")
    ds = ds_map[selected_label]
    st.session_state["active_dataset_id"] = ds.id

    try:
        df = rt.datasets.load_dataframe(ds.id)
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        return

    stats = compute_dataset_stats(df, text_col="text")
    dark = bool(st.session_state.get("dark_theme", True))

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Docs", f"{stats.total_documents:,}")
    k2.metric("Empty / Missing", f"{stats.empty_documents} / {stats.missing_values}")
    k3.metric("Duplicates", f"{stats.duplicate_documents} ({stats.duplicate_rate}%)")
    k4.metric("Avg Words / Chars", f"{stats.avg_word_count} / {stats.avg_char_count}")
    k5.metric("Unique Vocab", f"{stats.unique_vocab_estimate:,}")

    st.caption(
        f"Path: `{ds.relative_path}` · Min/Max words: **{stats.min_word_count} / {stats.max_word_count}** · "
        f"Min/Max chars: **{stats.min_char_count} / {stats.max_char_count}**"
    )

    # Visualizations
    vtab1, vtab2, vtab3 = st.tabs(["Length & Size", "Vocabulary & Frequency", "Duplicates"])
    with vtab1:
        c1, c2 = st.columns(2)
        c1.plotly_chart(word_count_histogram(df, dark=dark), use_container_width=True)
        c2.plotly_chart(char_size_histogram(df, dark=dark), use_container_width=True)
    with vtab2:
        c1, c2 = st.columns(2)
        c1.plotly_chart(top_words_bar(stats, limit=20, dark=dark), use_container_width=True)
        c2.plotly_chart(word_frequency_curve(stats, dark=dark), use_container_width=True)
    with vtab3:
        st.plotly_chart(duplicate_breakdown_pie(stats, dark=dark), use_container_width=True)

    # Search & Filtering (never mutates original dataset)
    st.markdown("#### Filter & Search Documents")
    fc1, fc2, fc3, fc4 = st.columns([2.2, 1.0, 1.0, 1.0])
    search = fc1.text_input("Keyword / regex search", placeholder="e.g. neural|transformer", key=f"flt_q_{ds.id}")
    use_regex = fc2.checkbox("Regex", value=False, key=f"flt_re_{ds.id}")
    exclude_empty = fc3.checkbox("Drop empty", value=False, key=f"flt_emp_{ds.id}")
    exclude_dups = fc4.checkbox("Drop dupes", value=False, key=f"flt_dup_{ds.id}")

    max_w = max(1, stats.max_word_count)
    w_range = st.slider(
        "Word count range",
        min_value=0,
        max_value=max_w,
        value=(0, max_w),
        key=f"flt_wrange_{ds.id}",
    )

    flt = DatasetFilterRequest(
        search=search,
        use_regex=use_regex,
        min_words=w_range[0],
        max_words=w_range[1],
        exclude_empty=exclude_empty,
        exclude_duplicates=exclude_dups,
    )

    try:
        filtered = rt.datasets.filter_dataset(ds.id, flt)
    except ValueError as exc:
        st.error(str(exc))
        return

    st.caption(f"Showing **{len(filtered):,}** of **{len(df):,}** documents (original dataset remains unmodified).")

    # Row exclusion selector
    exclude_ids = st.multiselect(
        "Manually exclude row indices (optional)",
        options=filtered.index.tolist()[:500],
        key=f"flt_excl_{ds.id}",
    )
    if exclude_ids:
        flt.exclude_indices = [int(i) for i in exclude_ids]
        filtered = filtered.drop(index=exclude_ids, errors="ignore")

    preview_df = filtered.head(200).copy()
    st.dataframe(preview_df, use_container_width=True, height=300)

    # Individual document preview
    if not filtered.empty:
        with st.expander("Preview Single Document"):
            pick_idx = st.selectbox("Row index", options=filtered.index.tolist()[:500], key=f"doc_prev_{ds.id}")
            row = filtered.loc[pick_idx]
            st.markdown(f"**doc_id:** `{row.get('doc_id', pick_idx)}` · **source:** `{row.get('source_file', '')}`")
            st.text_area("Document text", value=str(row.get("text", "")), height=180, disabled=True)

    # Save subset as new immutable dataset
    st.markdown("#### Save Filtered Subset as New Dataset")
    sc1, sc2 = st.columns([2.5, 1.0])
    subset_name = sc1.text_input("Subset dataset name", value=f"{ds.name}_filtered", key=f"sub_name_{ds.id}")
    if sc2.button("Save Subset", type="primary", use_container_width=True, disabled=filtered.empty):
        new_ds = rt.datasets.save_filtered_subset(ds.id, subset_name.strip() or f"{ds.name}_filtered", flt)
        st.success(f"Saved subset **{new_ds.name}** (`{new_ds.num_documents:,}` docs) → `{new_ds.relative_path}`")
