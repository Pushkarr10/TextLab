"""Stage 2 — Backend Dataset Filtering (Participant, Temporal, Content) & Version Saving."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from backend.app.datasets.filtering import parse_timestamp_series
from backend.app.models.schemas import DatasetFilterRequest
from backend.app.services.runtime import TextLabRuntime
from frontend.components import (
    get_active_dataset,
    render_dataset_context,
    render_empty_state,
    render_next_stage_bar,
    render_stage_header,
)
from frontend.state import cached_load_df


def _split_csv_terms(raw: str) -> list[str]:
    return [t.strip() for t in raw.split(",") if t.strip()]


def render_filter_stage(rt: TextLabRuntime, project_id: str) -> None:
    render_stage_header(
        "Stage 2 of 6",
        "Dataset Filtering",
        "Narrow the dataset by participant, time range, or content before exploration and preprocessing. "
        "Filtering runs in the backend and saves a new immutable dataset version.",
    )

    ds = get_active_dataset(rt, project_id)
    if ds is None:
        render_empty_state(
            "No dataset imported yet",
            "Import a ZIP archive in Stage 1 to start filtering.",
            cta_label="Go to Stage 1: Import",
            target_stage="import",
        )
        return

    render_dataset_context(rt, ds)

    # Allow quick jump back to original raw dataset
    root_ds = rt.datasets.get_root_dataset(ds.id)
    if root_ds and root_ds.id != ds.id:
        if st.button(f"↩ Return to original raw dataset ({root_ds.name})"):
            st.session_state["active_dataset_id"] = root_ds.id
            st.rerun()

    df = cached_load_df(ds.id, ds.sha256)
    meta = ds.metadata_summary

    # Filter state reset button key
    rk = f"flt_reset_v_{ds.id}"
    reset_ver = st.session_state.get(rk, 0)
    k = lambda name: f"flt_{ds.id}_{reset_ver}_{name}"

    col_reset_l, col_reset_r = st.columns([4.0, 1.0])
    col_reset_l.caption("Configure only the filters you need. Empty filters pass all records through.")
    if col_reset_r.button("Reset Filters", use_container_width=True):
        st.session_state[rk] = reset_ver + 1
        st.rerun()

    # ── A0. Record Type Filtering (raw parsed conversational TXT records) ───
    selected_record_types: list[str] = []
    multiline_only = False
    if meta.record_type_counts:
        with st.expander("Record Type Filtering", expanded=True):
            rt_counts = meta.record_type_counts
            st.caption(
                "Detected types: "
                + " · ".join(f"**{t}**: {c:,}" for t, c in sorted(rt_counts.items(), key=lambda x: -x[1]))
            )
            all_types = list(rt_counts.keys())
            rt_mode = st.radio(
                "Quick preset",
                ["Messages only (recommended)", "Keep all types", "Custom selection"],
                index=1,
                horizontal=True,
                key=k("rt_preset"),
            )
            if rt_mode == "Messages only (recommended)" and "message" in all_types:
                selected_record_types = ["message"]
            elif rt_mode == "Custom selection":
                selected_record_types = st.multiselect(
                    "Include record types",
                    options=all_types,
                    default=[t for t in all_types if t == "message"] or all_types,
                    key=k("rt_custom"),
                )
            multiline_only = st.checkbox("Multiline messages only", value=False, key=k("ml_only"))

    # ── A. Participant Filtering ────────────────────────────────────────────
    selected_participants: list[str] = []
    excluded_participants: list[str] = []
    with st.expander("Participant Filtering", expanded=meta.has_sender):
        if meta.has_sender:
            all_parts = meta.participants
            mode = st.radio(
                "Selection mode",
                ["Include selected", "Exclude selected"],
                horizontal=True,
                key=k("pmode"),
            )
            if mode == "Include selected":
                selected_participants = st.multiselect(
                    "Keep only messages from",
                    options=all_parts,
                    default=all_parts,
                    key=k("pinc"),
                )
                # If all are selected, keep filter empty for cleaner active summary
                if set(selected_participants) == set(all_parts):
                    selected_participants = []
            else:
                excluded_participants = st.multiselect(
                    "Exclude messages from",
                    options=all_parts,
                    default=[],
                    key=k("pexc"),
                )
        else:
            st.caption("No sender/participant column was mapped for this dataset.")

    # ── B. Temporal Filtering ───────────────────────────────────────────────
    start_date_str = end_date_str = None
    selected_years: list[int] = []
    selected_months: list[int] = []
    hour_range: tuple[int, int] | None = None
    drop_invalid_ts = False
    with st.expander("Temporal Filtering", expanded=meta.has_timestamp):
        if meta.has_timestamp and meta.date_min and meta.date_max:
            st.caption(
                f"Available range: **{meta.date_min[:10]}** to **{meta.date_max[:10]}** "
                f"({meta.valid_timestamps:,} valid, {meta.invalid_timestamps:,} unparsed)"
            )
            ts_parsed = parse_timestamp_series(df[ds.timestamp_field]) if ds.timestamp_field in df.columns else pd.Series(dtype="datetime64[ns]")
            valid_ts = ts_parsed.dropna()
            min_d = valid_ts.min().date()
            max_d = valid_ts.max().date()
            years_avail = sorted(int(y) for y in valid_ts.dt.year.unique())
            months_avail = sorted(int(m) for m in valid_ts.dt.month.unique())

            tc1, tc2 = st.columns(2)
            d_range = tc1.date_input("Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d, key=k("drange"))
            if isinstance(d_range, (tuple, list)) and len(d_range) == 2:
                d0, d1 = d_range
                if d0 != min_d:
                    start_date_str = d0.isoformat()
                if d1 != max_d:
                    end_date_str = d1.isoformat()
            elif isinstance(d_range, dt.date):
                start_date_str = d_range.isoformat()

            selected_years = tc2.multiselect("Filter by year (optional)", options=years_avail, key=k("years"))
            tc3, tc4 = st.columns(2)
            selected_months = tc3.multiselect(
                "Filter by month number (optional)",
                options=months_avail,
                format_func=lambda m: dt.date(2000, m, 1).strftime("%B"),
                key=k("months"),
            )
            use_hours = tc4.checkbox("Filter by time of day (hours)", value=False, key=k("use_hrs"))
            if use_hours:
                hour_range = st.slider("Hour range (24h)", 0, 23, (0, 23), key=k("hrange"))
            drop_invalid_ts = st.checkbox("Drop rows with missing/invalid timestamps", value=False, key=k("drop_ts"))
        else:
            st.caption("No valid timestamp column was detected for this dataset.")

    # ── C. Content & Structural Filtering ───────────────────────────────────
    with st.expander("Content & Structural Filtering", expanded=True):
        cc1, cc2, cc3 = st.columns([1.8, 1.0, 1.8])
        inc_raw = cc1.text_input("Include keywords (comma-separated)", placeholder="e.g. project, meeting", key=k("inc"))
        inc_mode = cc2.selectbox("Match mode", ["any", "all"], key=k("inc_mode"))
        exc_raw = cc3.text_input("Exclude keywords (comma-separated)", placeholder="e.g. deleted, media omitted", key=k("exc"))

        cc4, cc5 = st.columns(2)
        exact_phrase = cc4.text_input("Exact phrase", placeholder="exact substring match", key=k("phrase"))
        expr_raw = cc5.text_input("Match expressions (whole-word, comma-separated)", placeholder="e.g. hmm, okay, lol", key=k("exprs"))

        cc6, cc7, cc8 = st.columns([2.0, 0.9, 0.9])
        search = cc6.text_input("Search / Regex", placeholder="optional regex or search text", key=k("search"))
        use_regex = cc7.checkbox("Regex", value=False, key=k("regex"))
        case_sens = cc8.checkbox("Case sensitive", value=False, key=k("case"))

        sc1, sc2, sc3, sc4 = st.columns(4)
        min_w = sc1.number_input("Min words", min_value=0, value=0, step=1, key=k("minw"))
        max_w_val = sc2.number_input("Max words (0 = no cap)", min_value=0, value=0, step=5, key=k("maxw"))
        exclude_empty = sc3.checkbox("Drop empty", value=False, key=k("drop_emp"))
        exclude_dupes = sc4.checkbox("Drop duplicates", value=False, key=k("drop_dup"))

        fc1, fc2, fc3 = st.columns(3)
        emoji_opt = fc1.selectbox("Emoji filter", ["All", "Only with emoji", "Only without emoji"], key=k("emo"))
        url_opt = fc2.selectbox("URL filter", ["All", "Only with URL", "Only without URL"], key=k("url"))
        num_opt = fc3.selectbox("Number filter", ["All", "Only with numbers", "Only without numbers"], key=k("num"))

    flt = DatasetFilterRequest(
        selected_record_types=selected_record_types,
        multiline_only=multiline_only,
        selected_participants=selected_participants,
        excluded_participants=excluded_participants,
        start_date=start_date_str,
        end_date=end_date_str,
        selected_years=selected_years,
        selected_months=selected_months,
        hour_start=hour_range[0] if hour_range else None,
        hour_end=hour_range[1] if hour_range else None,
        drop_invalid_timestamps=drop_invalid_ts,
        include_keywords=_split_csv_terms(inc_raw),
        include_mode=inc_mode,  # type: ignore[arg-type]
        exclude_keywords=_split_csv_terms(exc_raw),
        exact_phrase=exact_phrase,
        expressions=_split_csv_terms(expr_raw),
        search=search,
        use_regex=use_regex,
        case_sensitive=case_sens,
        min_words=int(min_w) if min_w > 0 else None,
        max_words=int(max_w_val) if max_w_val > 0 else None,
        exclude_empty=exclude_empty,
        exclude_duplicates=exclude_dupes,
        require_emoji=True if emoji_opt == "Only with emoji" else (False if emoji_opt == "Only without emoji" else None),
        require_url=True if url_opt == "Only with URL" else (False if url_opt == "Only without URL" else None),
        require_number=True if num_opt == "Only with numbers" else (False if num_opt == "Only without numbers" else None),
    )

    try:
        filtered_df, summary = rt.datasets.filter_with_summary(ds.id, flt)
    except ValueError as exc:
        st.error(str(exc))
        return

    # ── D. Live Filter Summary & Preview ────────────────────────────────────
    st.markdown('<div class="tl-divider"></div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Before filtering", f"{summary.total_before:,}")
    m2.metric("Remaining", f"{summary.remaining:,}")
    m3.metric("Excluded", f"{summary.excluded:,}")
    m4.metric("Retention", f"{summary.retention_pct}%")

    if summary.active_filters:
        st.caption("Active filters: " + " · ".join(summary.active_filters))
    else:
        st.caption("No active filters — preview matches source dataset.")

    st.dataframe(filtered_df.head(150), use_container_width=True, height=280)

    # Save as reproducible filtered dataset version
    sv1, sv2 = st.columns([2.6, 1.2])
    subset_name = sv1.text_input("Save filtered version as", value=f"{ds.name}_filtered", key=k("save_name"))
    if sv2.button("Save Filtered Version", type="primary", use_container_width=True, disabled=filtered_df.empty):
        new_ds = rt.datasets.save_filtered_subset(ds.id, subset_name.strip() or f"{ds.name}_filtered", flt)
        st.session_state["active_dataset_id"] = new_ds.id
        st.success(f"Saved **{new_ds.name}** (v{new_ds.version}, {new_ds.num_documents:,} records) — active dataset updated.")
        st.rerun()

    render_next_stage_bar(
        "Continue to Exploration →",
        "explore",
        secondary_label="← Back to Import",
        secondary_stage="import",
    )
