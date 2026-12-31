"""Workflow state, zero-hop runtime singleton, and SHA-keyed analytics caching."""
from __future__ import annotations

import streamlit as st

from backend.app.intelligence.conversational import analyze_conversational
from backend.app.intelligence.emojis import analyze_emojis
from backend.app.intelligence.expressions import track_expressions
from backend.app.intelligence.hmm_tracker import analyze_hmm_length_over_time
from backend.app.intelligence.ngrams import analyze_ngrams
from backend.app.intelligence.overview import compute_overview
from backend.app.intelligence.temporal import analyze_temporal
from backend.app.intelligence.vocabulary import analyze_vocabulary
from backend.app.services.runtime import TextLabRuntime

WORKFLOW_STAGES: tuple[tuple[str, str], ...] = (
    ("import", "1. Dataset Import"),
    ("filter", "2. Dataset Filtering"),
    ("explore", "3. Exploration & Intelligence"),
    ("preprocess", "4. Text Preprocessing"),
    ("experiment", "5. NLP Experimentation"),
    ("lab", "6. Advanced Python Lab"),
)

UTILITY_PAGES: tuple[tuple[str, str], ...] = (
    ("saved", "Saved Analyses"),
    ("settings", "Settings"),
)


RUNTIME_VERSION = "0.3.1"


@st.cache_resource(show_spinner=False)
def _build_runtime(version: str = RUNTIME_VERSION) -> TextLabRuntime:
    """Singleton in-process backend runtime (~0 ms IPC overhead)."""
    return TextLabRuntime()


def get_runtime() -> TextLabRuntime:
    rt = _build_runtime(RUNTIME_VERSION)
    if not hasattr(rt.ingestion, "register_raw_text_dataset"):
        _build_runtime.clear()
        rt = _build_runtime(RUNTIME_VERSION)
    return rt


def init_session_state() -> None:
    defaults = {
        "dark_theme": True,
        "active_project_id": None,
        "active_dataset_id": None,
        "active_stage": "import",
        "kernel_timeout": 60.0,
        "editor_tabs": {},
        "active_tab": {},
        "last_execution": {},
        "pending_ingestion": None,
        "extracted_batch": None,
        "last_explore_dataset": None,
        "filter_state": {},       # dataset_id -> dict of filter widget values
        "preprocess_preview": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def get_project_tabs(project_id: str, default_dataset_path: str | None = None) -> dict[str, dict]:
    tabs_by_proj = st.session_state["editor_tabs"]
    if project_id not in tabs_by_proj or not tabs_by_proj[project_id]:
        load_line = (
            f'df = pd.read_csv("{default_dataset_path}")\ndf.head()\n'
            if default_dataset_path
            else "print('Processed files:', os.listdir('data/processed'))\n"
        )
        tabs_by_proj[project_id] = {
            "analysis.py": {
                "path": "scripts/analysis.py",
                "code": (
                    "# Persistent IPython workspace — variables stay in memory across runs.\n"
                    "import os\n"
                    "import pandas as pd\n\n"
                    f"{load_line}"
                ),
                "dirty": False,
            }
        }
        st.session_state["active_tab"][project_id] = "analysis.py"
    return tabs_by_proj[project_id]


def open_code_in_lab(project_id: str, tab_name: str, code: str, script_path: str | None = None) -> None:
    """Open an editable script directly in Stage 6 Python Lab."""
    tabs_map = get_project_tabs(project_id)
    rel = script_path or f"scripts/{tab_name}"
    tabs_map[tab_name] = {"path": rel, "code": code, "dirty": True}
    st.session_state["active_tab"][project_id] = tab_name
    st.session_state["active_stage"] = "lab"


# ── Cached data loaders & analytics keyed by dataset_id + sha256 ────────────

@st.cache_data(show_spinner=False, max_entries=12)
def cached_load_df(dataset_id: str, sha256: str):
    rt = get_runtime()
    return rt.datasets.load_dataframe(dataset_id)


@st.cache_data(show_spinner=False, max_entries=24)
def cached_overview(dataset_id: str, sha256: str, sender_col: str | None, ts_col: str | None):
    df = cached_load_df(dataset_id, sha256)
    return compute_overview(df, sender_col=sender_col, timestamp_col=ts_col)


@st.cache_data(show_spinner=False, max_entries=24)
def cached_temporal(dataset_id: str, sha256: str, sender_col: str | None, ts_col: str | None, grouping: str, rolling_window: int):
    df = cached_load_df(dataset_id, sha256)
    return analyze_temporal(df, timestamp_col=ts_col, sender_col=sender_col, grouping=grouping, rolling_window=rolling_window)  # type: ignore[arg-type]


@st.cache_data(show_spinner=False, max_entries=24)
def cached_vocabulary(dataset_id: str, sha256: str, top_n: int, min_len: int, extra_sw: tuple[str, ...]):
    df = cached_load_df(dataset_id, sha256)
    return analyze_vocabulary(df, top_n=top_n, min_word_len=min_len, custom_stopwords=list(extra_sw))


@st.cache_data(show_spinner=False, max_entries=24)
def cached_ngrams(dataset_id: str, sha256: str, n: int, sender_col: str | None, ts_col: str | None, remove_sw: bool, tracked: str):
    df = cached_load_df(dataset_id, sha256)
    return analyze_ngrams(
        df,
        n=n,
        sender_col=sender_col,
        timestamp_col=ts_col,
        remove_stopwords=remove_sw,
        tracked_ngram=tracked or None,
    )


@st.cache_data(show_spinner=False, max_entries=24)
def cached_emojis(dataset_id: str, sha256: str, sender_col: str | None, ts_col: str | None):
    df = cached_load_df(dataset_id, sha256)
    return analyze_emojis(df, sender_col=sender_col, timestamp_col=ts_col)


@st.cache_data(show_spinner=False, max_entries=24)
def cached_expressions(
    dataset_id: str,
    sha256: str,
    expressions: tuple[str, ...],
    sender_col: str | None,
    ts_col: str | None,
    case_sensitive: bool,
    whole_word: bool,
    group_items: tuple[tuple[str, str], ...],
):
    df = cached_load_df(dataset_id, sha256)
    return track_expressions(
        df,
        list(expressions),
        sender_col=sender_col,
        timestamp_col=ts_col,
        case_sensitive=case_sensitive,
        whole_word=whole_word,
        group_variants=dict(group_items) if group_items else None,
    )


@st.cache_data(show_spinner=False, max_entries=24)
def cached_conversational(dataset_id: str, sha256: str, sender_col: str | None, ts_col: str | None, response_max_min: float):
    df = cached_load_df(dataset_id, sha256)
    return analyze_conversational(
        df,
        sender_col=sender_col,
        timestamp_col=ts_col,
        response_max_minutes=response_max_min,
    )


@st.cache_data(show_spinner=False, max_entries=24)
def cached_hmm_tracker(
    dataset_id: str,
    sha256: str,
    sender_col: str | None,
    ts_col: str | None,
    prefix: str,
    repeat_char: str,
    min_repeats: int,
    grouping: str,
):
    df = cached_load_df(dataset_id, sha256)
    return analyze_hmm_length_over_time(
        df,
        sender_col=sender_col,
        timestamp_col=ts_col,
        prefix=prefix,
        repeat_char=repeat_char,
        min_repeats=min_repeats,
        grouping=grouping,  # type: ignore[arg-type]
    )
