"""Stage 4 — Configurable Text Preprocessing Pipeline with Before/After Diff & Versioning."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.app.models.schemas import PreprocessingConfig
from backend.app.preprocessing.pipeline import run_preprocessing
from backend.app.services.runtime import TextLabRuntime
from frontend.components import (
    get_active_dataset,
    render_dataset_context,
    render_empty_state,
    render_next_stage_bar,
    render_stage_header,
)
from frontend.state import cached_load_df


def render_preprocess_stage(rt: TextLabRuntime, project_id: str) -> None:
    render_stage_header(
        "Stage 4 of 6",
        "Text Preprocessing",
        "Configure an explicit, reproducible text cleaning pipeline. Inspect side-by-side diffs before saving "
        "a new processed dataset version — raw and filtered versions are never modified.",
    )

    ds = get_active_dataset(rt, project_id)
    if ds is None:
        render_empty_state(
            "No dataset selected",
            "Import a dataset in Stage 1 before preprocessing.",
            cta_label="Go to Stage 1: Import",
            target_stage="import",
        )
        return

    render_dataset_context(rt, ds)
    df = cached_load_df(ds.id, ds.sha256)

    # Toggleable 12-operation pipeline grid
    c1, c2, c3 = st.columns(3)
    with c1:
        st.caption("**Normalization**")
        lowercase = st.checkbox("Lowercase conversion", value=False, key=f"pp_lc_{ds.id}")
        normalize_ws = st.checkbox("Normalize whitespace", value=True, key=f"pp_ws_{ds.id}")
        remove_html = st.checkbox("Remove HTML tags", value=False, key=f"pp_html_{ds.id}")
        drop_empty = st.checkbox("Drop empty rows after cleaning", value=False, key=f"pp_drop_{ds.id}")

    with c2:
        st.caption("**Symbols & Noise**")
        url_mode = st.selectbox("URL handling", ["keep", "remove", "replace"], key=f"pp_url_{ds.id}")
        num_mode = st.selectbox("Number handling", ["keep", "remove", "replace"], key=f"pp_num_{ds.id}")
        emoji_mode = st.selectbox("Emoji handling", ["keep", "remove", "replace"], key=f"pp_emo_{ds.id}")
        remove_punct = st.checkbox("Remove punctuation", value=False, key=f"pp_punct_{ds.id}")
        special_mode = "remove" if st.checkbox("Remove special characters", value=False, key=f"pp_spec_{ds.id}") else "keep"

    with c3:
        st.caption("**Linguistic Steps**")
        remove_sw = st.checkbox("Remove stopwords", value=False, key=f"pp_sw_{ds.id}")
        extra_sw_raw = st.text_input("Extra stopwords (comma-separated)", placeholder="optional", key=f"pp_esw_{ds.id}")
        tokenize = st.checkbox("Tokenize (add `tokens` column)", value=False, key=f"pp_tok_{ds.id}")
        tokenizer = st.selectbox("Tokenizer", ["regex", "whitespace"], key=f"pp_tok_m_{ds.id}")
        stemming = st.checkbox("Stemming (Porter)", value=False, key=f"pp_stem_{ds.id}")
        lemmatization = st.checkbox("Lemmatization (WordNet if available)", value=False, key=f"pp_lem_{ds.id}")

    cfg = PreprocessingConfig(
        lowercase=lowercase,
        normalize_whitespace=normalize_ws,
        remove_html=remove_html,
        url_mode=url_mode,  # type: ignore[arg-type]
        number_mode=num_mode,  # type: ignore[arg-type]
        emoji_mode=emoji_mode,  # type: ignore[arg-type]
        remove_punctuation=remove_punct,
        special_chars_mode=special_mode,  # type: ignore[arg-type]
        remove_stopwords=remove_sw,
        custom_stopwords=[w.strip() for w in extra_sw_raw.split(",") if w.strip()],
        tokenize=tokenize,
        tokenizer=tokenizer,  # type: ignore[arg-type]
        stemming=stemming,
        lemmatization=lemmatization,
        drop_empty_after=drop_empty,
    )

    out_df, report = run_preprocessing(df, cfg)

    st.markdown('<div class="tl-divider"></div>', unsafe_allow_html=True)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Original docs", f"{report['original_count']:,}")
    m2.metric("Processed docs", f"{report['processed_count']:,}")
    m3.metric("Removed", f"{report['removed_count']:,}")
    m4.metric("Changed", f"{report['changed_count']:,}")
    m5.metric("Vocab delta", f"{report['vocab_delta']:+,}", delta=f"{report['vocab_before']:,} → {report['vocab_after']:,}")

    for note in report["notes"]:
        st.warning(note)

    # Side-by-side before/after comparison
    st.markdown("#### Before vs After Preview")
    diff_rows = report["preview_diffs"]
    if diff_rows:
        st.dataframe(pd.DataFrame(diff_rows), use_container_width=True, hide_index=True, height=300)
    else:
        st.caption("No documents to preview.")

    with st.expander("Reproducible pipeline configuration (JSON)"):
        st.json(report["config"])

    # Save immutable processed dataset version
    sv1, sv2 = st.columns([2.6, 1.2])
    out_name = sv1.text_input("Save processed version as", value=f"{ds.name}_processed", key=f"pp_name_{ds.id}")
    if sv2.button("Save Processed Version", type="primary", use_container_width=True, disabled=out_df.empty):
        saved = rt.datasets.register_dataframe(
            project_id=project_id,
            name=out_name.strip() or f"{ds.name}_processed",
            df=out_df,
            original_filename=f"preprocessed_from_{ds.name}",
            source_format="processed",
            stage="processed",
            text_field=ds.text_field,
            doc_id_field=ds.doc_id_field,
            sender_field=ds.sender_field,
            timestamp_field=ds.timestamp_field,
            raw_relative_path=ds.raw_relative_path,
            target_subdir="data/processed",
            parent_dataset_id=ds.id,
            processing_meta=report["config"],
        )
        st.session_state["active_dataset_id"] = saved.id
        st.success(f"Saved **{saved.name}** (v{saved.version}) — active dataset updated.")
        st.rerun()

    render_next_stage_bar(
        "Continue to NLP Experimentation →",
        "experiment",
        secondary_label="← Back to Exploration",
        secondary_stage="explore",
    )
