"""Stage 3 — Dataset Exploration & Intelligence (Overview, Temporal, Vocab, N-grams, Emojis, Conversational, Search)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.app.services.runtime import TextLabRuntime
from backend.app.visualization.charts import (
    char_size_histogram,
    composition_bar,
    horizontal_bar_chart,
    hourly_activity_bar,
    line_series_chart,
    monthly_calendar_bar,
    simple_bar_chart,
    temporal_participant_chart,
    temporal_series_chart,
    word_count_histogram,
)
from frontend.components import (
    get_active_dataset,
    render_dataset_context,
    render_empty_state,
    render_next_stage_bar,
    render_stage_header,
)
from frontend.state import (
    cached_conversational,
    cached_emojis,
    cached_expressions,
    cached_hmm_tracker,
    cached_load_df,
    cached_ngrams,
    cached_overview,
    cached_temporal,
    cached_vocabulary,
)


def render_explore_stage(rt: TextLabRuntime, project_id: str) -> None:
    render_stage_header(
        "Stage 3 of 6",
        "Dataset Exploration & Intelligence",
        "All metrics and charts are calculated live from the active dataset version (including any participant or date filters). "
        "Statistics are purely descriptive and linguistic.",
    )

    ds = get_active_dataset(rt, project_id)
    if ds is None:
        render_empty_state(
            "No dataset selected",
            "Import a dataset in Stage 1 before running statistical exploration.",
            cta_label="Go to Stage 1: Import",
            target_stage="import",
        )
        return

    st.session_state["last_explore_dataset"] = ds.id
    render_dataset_context(rt, ds)
    dark = bool(st.session_state.get("dark_theme", True))

    tabs = st.tabs(
        [
            "Overview",
            "Temporal",
            "Vocabulary",
            "N-grams",
            "Emojis & Expressions",
            "Conversational",
            "Custom Search",
        ]
    )

    # ── Tab 1: Overview ─────────────────────────────────────────────────────
    with tabs[0]:
        ov = cached_overview(ds.id, ds.sha256, ds.sender_field, ds.timestamp_field)
        df = cached_load_df(ds.id, ds.sha256)

        r1 = st.columns(5)
        r1[0].metric("Documents", f"{ov['total_documents']:,}")
        r1[1].metric("Total words", f"{ov['total_words']:,}")
        r1[2].metric("Total chars", f"{ov['total_characters']:,}")
        r1[3].metric("Avg / median words", f"{ov['avg_words_per_doc']} / {ov['median_words_per_doc']}")
        r1[4].metric("Unique vocab", f"{ov['unique_vocab_size']:,}")

        r2 = st.columns(5)
        r2[0].metric("Min / max words", f"{ov['min_words']} / {ov['max_words']}")
        r2[1].metric("Empty docs", f"{ov['empty_documents']:,}")
        r2[2].metric("Duplicates", f"{ov['duplicate_documents']:,} ({ov['duplicate_rate_pct']}%)")
        r2[3].metric("Missing values", f"{ov['missing_values']:,}")
        r2[4].metric("Participants", f"{ov['unique_participants']}" if ov["has_sender"] else "—")

        if ov["has_timestamp"] and ov["date_min"] and ov["date_max"]:
            st.caption(f"Date coverage: **{ov['date_min']}** to **{ov['date_max']}** ({ov['valid_timestamps']:,} valid, {ov['invalid_timestamps']:,} unparsed)")

        if df.empty:
            st.info("Active dataset has 0 records.")
        else:
            c1, c2 = st.columns(2)
            c1.plotly_chart(word_count_histogram(df, dark=dark), use_container_width=True)
            c2.plotly_chart(char_size_histogram(df, dark=dark), use_container_width=True)
            st.plotly_chart(composition_bar(ov, dark=dark), use_container_width=True)

            st.download_button(
                "Export active dataset CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name=f"{ds.name}.csv",
                mime="text/csv",
            )

    # ── Tab 2: Temporal ─────────────────────────────────────────────────────
    with tabs[1]:
        tc1, tc2 = st.columns([1.2, 1.2])
        grouping = tc1.selectbox("Group by", ["day", "week", "month", "year"], index=0, key=f"tmp_g_{ds.id}")
        roll_w = tc2.slider("Rolling average window (periods)", 1, 30, 7, key=f"tmp_w_{ds.id}")
        temp = cached_temporal(ds.id, ds.sha256, ds.sender_field, ds.timestamp_field, grouping, roll_w)
        if not temp.get("available"):
            st.info(temp.get("reason", "Temporal analytics unavailable for this dataset."))
        else:
            tm = st.columns(4)
            tm[0].metric("Peak day", f"{temp['peak_day']['date']} ({temp['peak_day']['count']})")
            tm[1].metric("Peak hour", f"{temp['peak_hour']:02d}:00")
            tm[2].metric("Weekday msgs", f"{temp['weekday_vs_weekend']['weekday']:,}")
            tm[3].metric("Weekend msgs", f"{temp['weekday_vs_weekend']['weekend']:,}")

            st.plotly_chart(temporal_series_chart(temp, dark=dark), use_container_width=True)
            if temp.get("participant_series"):
                st.plotly_chart(temporal_participant_chart(temp, dark=dark), use_container_width=True)

            c1, c2 = st.columns(2)
            c1.plotly_chart(hourly_activity_bar(temp, dark=dark), use_container_width=True)
            c2.plotly_chart(monthly_calendar_bar(temp, dark=dark), use_container_width=True)

            if temp.get("longest_gaps"):
                with st.expander("Longest inactive periods"):
                    st.dataframe(pd.DataFrame(temp["longest_gaps"]), use_container_width=True, hide_index=True)

    # ── Tab 3: Vocabulary ───────────────────────────────────────────────────
    with tabs[2]:
        vc1, vc2, vc3 = st.columns([1.0, 1.0, 2.2])
        top_n = vc1.selectbox("Top N words", [10, 20, 50, 100], index=1, key=f"voc_n_{ds.id}")
        min_len = vc2.number_input("Min word length", min_value=1, max_value=10, value=2, key=f"voc_l_{ds.id}")
        extra_sw_raw = vc3.text_input("Extra stopwords (comma-separated)", placeholder="e.g. ok, yeah, hmm", key=f"voc_sw_{ds.id}")
        extra_sw = tuple(w.strip().lower() for w in extra_sw_raw.split(",") if w.strip())

        voc = cached_vocabulary(ds.id, ds.sha256, int(top_n), int(min_len), extra_sw)
        vm = st.columns(4)
        vm[0].metric("Raw tokens", f"{voc['total_tokens_raw']:,}")
        vm[1].metric("Unique (raw)", f"{voc['unique_words_raw']:,}")
        vm[2].metric("Type-token ratio", f"{voc['type_token_ratio_raw']:.4f}")
        vm[3].metric("Avg word length", f"{voc['avg_word_length']} chars")

        mode = st.radio(
            "Frequency view",
            ["Raw words", f"Stopwords excluded ({voc['stopword_count_used']} stopwords)"],
            horizontal=True,
            key=f"voc_mode_{ds.id}",
        )
        rows = voc["top_raw"] if mode.startswith("Raw") else voc["top_filtered"]
        st.plotly_chart(
            horizontal_bar_chart(rows, "count", "word", f"Top {len(rows)} words", dark=dark, height=max(320, len(rows) * 18)),
            use_container_width=True,
        )

        c1, c2 = st.columns(2)
        c1.plotly_chart(
            simple_bar_chart(voc["word_length_distribution"], "length", "count", "Word length distribution", "Characters", "Occurrences", dark=dark),
            use_container_width=True,
        )
        c2.plotly_chart(
            simple_bar_chart(voc["char_frequency"][:20], "char", "count", "Top 20 character frequencies", "Character", "Occurrences", dark=dark),
            use_container_width=True,
        )

        with st.expander("Least frequent words sample"):
            st.dataframe(pd.DataFrame(voc["least_frequent"]), use_container_width=True, hide_index=True)

    # ── Tab 4: N-grams ──────────────────────────────────────────────────────
    with tabs[3]:
        nc1, nc2, nc3 = st.columns([1.0, 1.2, 1.8])
        n_val = nc1.selectbox("N-gram size", [1, 2, 3, 4], index=1, key=f"ng_n_{ds.id}")
        rem_sw = nc2.checkbox("Exclude stopwords", value=False, key=f"ng_sw_{ds.id}")
        track_ng = nc3.text_input("Track specific n-gram over time (optional)", placeholder="defaults to #1 n-gram", key=f"ng_tr_{ds.id}")
        ng = cached_ngrams(ds.id, ds.sha256, int(n_val), ds.sender_field, ds.timestamp_field, rem_sw, track_ng)

        nm = st.columns(2)
        nm[0].metric("Total n-grams", f"{ng['total_ngrams']:,}")
        nm[1].metric("Unique n-grams", f"{ng['unique_ngrams']:,}")

        st.plotly_chart(
            horizontal_bar_chart(ng["top"][:20], "count", "ngram", f"Top {min(20, len(ng['top']))} {n_val}-grams", dark=dark, height=380),
            use_container_width=True,
        )
        if ng.get("by_participant"):
            st.plotly_chart(
                simple_bar_chart(ng["by_participant"], "ngram", "count", "Top n-grams by participant", "", "Count", color_col="participant", dark=dark),
                use_container_width=True,
            )
        if ng.get("timeline"):
            st.plotly_chart(
                line_series_chart(ng["timeline"], "period", "count", f'Monthly frequency: "{ng["tracked_ngram"]}"', "Month", "Occurrences", dark=dark),
                use_container_width=True,
            )

    # ── Tab 5: Emojis & Expressions ─────────────────────────────────────────
    with tabs[4]:
        st.markdown("#### Unicode Emoji Analysis")
        emo = cached_emojis(ds.id, ds.sha256, ds.sender_field, ds.timestamp_field)
        em1, em2, em3, em4, em5 = st.columns(5)
        em1.metric("Total emojis", f"{emo['total_occurrences']:,}")
        em2.metric("Unique emojis", f"{emo['unique_emojis']:,}")
        em3.metric("Msgs with emoji", f"{emo['messages_with_emoji']:,}")
        em4.metric("Emoji / msg ratio", f"{emo['emoji_to_message_ratio']}")
        em5.metric("Emoji entropy", f"{emo['emoji_entropy']} bits")

        if emo["top_emojis"]:
            ec1, ec2 = st.columns([1.3, 1.0])
            ec1.plotly_chart(
                horizontal_bar_chart(emo["top_emojis"][:20], "count", "emoji", "Most frequent emojis", dark=dark, height=360),
                use_container_width=True,
            )
            ec2.dataframe(pd.DataFrame(emo["top_emojis"][:25]), use_container_width=True, hide_index=True, height=360)
            if emo["per_participant"]:
                st.dataframe(pd.DataFrame(emo["per_participant"]), use_container_width=True, hide_index=True)
            if emo["timeline"]:
                st.plotly_chart(
                    line_series_chart(emo["timeline"], "period", "emojis", "Emoji occurrences over time", "Month", "Emojis", dark=dark),
                    use_container_width=True,
                )
        else:
            st.caption("No Unicode emojis detected in the active dataset.")

        st.markdown('<div class="tl-divider"></div>', unsafe_allow_html=True)
        st.markdown("#### Expression Tracking")
        st.caption("Variants (e.g. `hmm`, `hmmm`, `hm`) are counted separately unless you explicitly define a group mapping.")
        ex1, ex2, ex3 = st.columns([2.2, 0.9, 0.9])
        expr_input = ex1.text_input(
            "Expressions (comma-separated)",
            value="hmm, hmmm, hm, okay, yeah, lol",
            key=f"expr_in_{ds.id}",
        )
        expr_case = ex2.checkbox("Case sensitive", value=False, key=f"expr_cs_{ds.id}")
        expr_word = ex3.checkbox("Whole word", value=True, key=f"expr_ww_{ds.id}")
        group_raw = st.text_input(
            "Optional variant grouping (format: `hmmm=hmm, hm=hmm`)",
            placeholder="leave blank to keep every variant distinct",
            key=f"expr_grp_{ds.id}",
        )
        grp_pairs: list[tuple[str, str]] = []
        for pair in group_raw.split(","):
            if "=" in pair:
                src, dst = pair.split("=", 1)
                if src.strip() and dst.strip():
                    grp_pairs.append((src.strip(), dst.strip()))

        expr_list = tuple(e.strip() for e in expr_input.split(",") if e.strip())
        if expr_list:
            ex_res = cached_expressions(
                ds.id, ds.sha256, expr_list, ds.sender_field, ds.timestamp_field,
                expr_case, expr_word, tuple(grp_pairs),
            )
            st.dataframe(pd.DataFrame(ex_res["summary"]), use_container_width=True, hide_index=True)
            if ex_res["by_participant"]:
                st.plotly_chart(
                    simple_bar_chart(ex_res["by_participant"], "expression", "count", "Expression occurrences by participant", "", "Count", color_col="participant", dark=dark),
                    use_container_width=True,
                )
            if ex_res["timeline"]:
                st.plotly_chart(
                    line_series_chart(ex_res["timeline"], "period", "count", "Expression frequency over time", "Month", "Occurrences", color_col="expression", dark=dark),
                    use_container_width=True,
                )

        # ── 'm' count in 'hmm...' against time ──────────────────────────────
        st.markdown('<div class="tl-divider"></div>', unsafe_allow_html=True)
        st.markdown("#### Elongation Lab: Number of `m` in `hmm` vs Time")
        hc1, hc2, hc3, hc4 = st.columns([1.0, 1.0, 1.0, 1.2])
        h_prefix = hc1.text_input("Prefix", value="h", max_chars=4, key=f"hmm_pre_{ds.id}")
        h_char = hc2.text_input("Repeated char", value="m", max_chars=2, key=f"hmm_chr_{ds.id}")
        h_min = hc3.number_input("Min repeats", min_value=1, max_value=10, value=1, key=f"hmm_min_{ds.id}")
        h_group = hc4.selectbox("Group by", ["day", "week", "month"], index=1, key=f"hmm_grp_{ds.id}")

        hmm_res = cached_hmm_tracker(
            ds.id, ds.sha256, ds.sender_field, ds.timestamp_field,
            h_prefix, h_char, int(h_min), h_group,
        )
        if hmm_res["total_occurrences"] == 0:
            st.caption(f"No `{h_prefix}{h_char}+` matches found in the active dataset.")
        else:
            hm1, hm2, hm3, hm4 = st.columns(4)
            hm1.metric("Total matches", f"{hmm_res['total_occurrences']:,}")
            hm2.metric(f"Avg `{h_char}` count", f"{hmm_res['avg_m_count']}")
            hm3.metric(f"Max `{h_char}` count", f"{hmm_res['max_m_count']}")
            hm4.metric("Distinct lengths", f"{hmm_res['unique_lengths']}")

            if hmm_res["timeline"]:
                import plotly.graph_objects as go
                from backend.app.visualization.theme import apply_chart_theme, palette

                tdf = pd.DataFrame(hmm_res["timeline"])
                cols_p = palette(dark)
                fig_tl = go.Figure()
                fig_tl.add_trace(go.Scatter(x=tdf["period_str"], y=tdf["avg_m"], name=f"Avg `{h_char}` count", mode="lines+markers", line=dict(color=cols_p[0], width=2)))
                fig_tl.add_trace(go.Scatter(x=tdf["period_str"], y=tdf["max_m"], name=f"Max `{h_char}` count", mode="lines+markers", line=dict(color=cols_p[4], dash="dot")))
                apply_chart_theme(fig_tl, f"Number of '{h_char}' in '{h_prefix}{h_char}+' over time ({h_group})", "Period", f"Count of '{h_char}'", dark)
                st.plotly_chart(fig_tl, use_container_width=True)

            if hmm_res["scatter"]:
                import plotly.express as px
                from backend.app.visualization.theme import apply_chart_theme, palette

                sdf = pd.DataFrame(hmm_res["scatter"])
                fig_sc = px.scatter(
                    sdf, x="timestamp_iso", y="m_count",
                    color="sender" if ds.sender_field else None,
                    hover_data=["token", "snippet"],
                    color_discrete_sequence=palette(dark),
                )
                apply_chart_theme(fig_sc, f"Every '{h_prefix}{h_char}+' occurrence by timestamp", "Timestamp", f"Number of '{h_char}'", dark, height=300)
                st.plotly_chart(fig_sc, use_container_width=True)

            dc1, dc2 = st.columns([1.2, 1.0])
            dc1.plotly_chart(
                simple_bar_chart(hmm_res["distribution"], "label", "occurrences", f"Length distribution ({h_prefix}{h_char}+)", "Variant", "Occurrences", dark=dark, height=280),
                use_container_width=True,
            )
            if hmm_res["by_participant"]:
                dc2.dataframe(pd.DataFrame(hmm_res["by_participant"]), use_container_width=True, hide_index=True, height=280)

    # ── Tab 6: Conversational Statistics ────────────────────────────────────
    with tabs[5]:
        max_resp = st.slider(
            "Response-time session cap (minutes)",
            min_value=30,
            max_value=2880,
            value=720,
            step=30,
            key=f"conv_cap_{ds.id}",
        )
        conv = cached_conversational(ds.id, ds.sha256, ds.sender_field, ds.timestamp_field, float(max_resp))
        if not conv.get("available"):
            st.info(conv.get("reason", "Map a sender/participant column in Stage 1 to unlock conversational statistics."))
        else:
            st.caption(
                f"Statistical metrics only (no psychological inference). Response definition: {conv['response_definition']}"
            )
            cm = st.columns(4)
            cm[0].metric("Questions (?)", f"{conv['total_questions']:,} ({conv['question_rate_pct']}%)")
            cm[1].metric("Turn alternations", f"{conv['alternations']:,} ({conv['alternation_rate_pct']}%)")
            if conv.get("inter_message_gaps"):
                cm[2].metric("Median gap", f"{conv['inter_message_gaps']['median_minutes']} min")
                cm[3].metric("Max gap", f"{conv['inter_message_gaps']['max_minutes']} min")

            st.plotly_chart(
                simple_bar_chart(conv["participants"], "participant", "messages", "Messages per participant", "", "Messages", dark=dark, height=280),
                use_container_width=True,
            )
            st.dataframe(pd.DataFrame(conv["participants"]), use_container_width=True, hide_index=True)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("##### Consecutive message runs")
                st.dataframe(pd.DataFrame(conv["consecutive_runs"]), use_container_width=True, hide_index=True)
            with c2:
                st.markdown("##### Response-time summary (minutes)")
                if conv["response_times"]:
                    st.dataframe(pd.DataFrame(conv["response_times"]), use_container_width=True, hide_index=True)
                else:
                    st.caption("No cross-participant response pairs within the cap or timestamps unavailable.")

    # ── Tab 7: Custom Search & Record Inspection ────────────────────────────
    with tabs[6]:
        df = cached_load_df(ds.id, ds.sha256)
        sc1, sc2, sc3 = st.columns([2.2, 1.0, 1.0])
        q = sc1.text_input("Search word or exact phrase", placeholder="e.g. deadline", key=f"cs_q_{ds.id}")
        cs_case = sc2.checkbox("Case sensitive", value=False, key=f"cs_case_{ds.id}")
        cs_regex = sc3.checkbox("Regex", value=False, key=f"cs_re_{ds.id}")

        matches = df
        if q.strip() and "text" in df.columns:
            texts = df["text"].fillna("").astype(str)
            try:
                matches = df[texts.str.contains(q, case=cs_case, regex=cs_regex, na=False)]
            except Exception as exc:
                st.error(f"Invalid pattern: {exc}")
                return

        if ds.sender_field and ds.sender_field in matches.columns:
            p_opts = ["All"] + sorted(matches[ds.sender_field].fillna("(Unknown)").astype(str).unique().tolist())
            pick_p = st.selectbox("Filter matches by participant", p_opts, key=f"cs_p_{ds.id}")
            if pick_p != "All":
                matches = matches[matches[ds.sender_field].fillna("(Unknown)").astype(str) == pick_p]

        st.caption(f"Matched **{len(matches):,}** of **{len(df):,}** records.")
        st.dataframe(matches.head(200), use_container_width=True, height=320)

        if not matches.empty:
            with st.expander("Inspect full record"):
                pick_idx = st.selectbox("Row index", matches.index.tolist()[:300], key=f"cs_idx_{ds.id}")
                row = matches.loc[pick_idx]
                st.caption(
                    f"doc_id: `{row.get('doc_id', pick_idx)}`"
                    + (f" · sender: `{row.get('sender', '')}`" if "sender" in row else "")
                    + (f" · timestamp: `{row.get('timestamp', '')}`" if "timestamp" in row else "")
                )
                st.text_area("Full text", value=str(row.get("text", "")), height=160, disabled=True)

    render_next_stage_bar(
        "Continue to Preprocessing →",
        "preprocess",
        secondary_label="← Back to Filtering",
        secondary_stage="filter",
    )
