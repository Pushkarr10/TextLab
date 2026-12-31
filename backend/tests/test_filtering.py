"""Tests for complete backend dataset filtering (participant, temporal, content, structural)."""
from __future__ import annotations

import pandas as pd
import pytest

from backend.app.datasets.filtering import apply_filters
from backend.app.models.schemas import DatasetFilterRequest, ProjectCreate


def _sample_chat_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "doc_id": [f"m{i}" for i in range(6)],
            "sender": ["Alice", "Bob", "Alice", "Bob", "Alice", "Charlie"],
            "timestamp": [
                "2025-01-10 09:00:00",
                "2025-01-10 09:05:00",
                "2025-02-14 21:30:00",
                "2025-02-14 21:35:00",
                "not-a-date",
                "2026-03-01 14:00:00",
            ],
            "text": [
                "Hey Bob check https://example.com 😊",
                "hmm okay sounds good 123",
                "Did you finish the project report?",
                "   ",
                "hmm yeah lol 👍👍",
                "project report draft ready",
            ],
        }
    )


def test_participant_and_temporal_filtering():
    df = _sample_chat_df()

    # Participant include
    out, summary = apply_filters(df, DatasetFilterRequest(selected_participants=["Alice"]))
    assert len(out) == 3
    assert summary.total_before == 6 and summary.remaining == 3 and summary.excluded == 3

    # Participant exclude
    out_ex, _ = apply_filters(df, DatasetFilterRequest(excluded_participants=["Alice", "Charlie"]))
    assert set(out_ex["sender"]) == {"Bob"}

    # Date range + invalid timestamp exclusion
    out_d, _ = apply_filters(df, DatasetFilterRequest(start_date="2025-02-01", end_date="2025-02-28"))
    assert len(out_d) == 2

    # Year & Month
    out_y, _ = apply_filters(df, DatasetFilterRequest(selected_years=[2026]))
    assert len(out_y) == 1 and out_y.iloc[0]["sender"] == "Charlie"

    out_m, _ = apply_filters(df, DatasetFilterRequest(selected_months=[1]))
    assert len(out_m) == 2

    # Hour-of-day filter
    out_h, _ = apply_filters(df, DatasetFilterRequest(hour_start=20, hour_end=23))
    assert len(out_h) == 2

    # Drop invalid timestamps
    out_valid_ts, _ = apply_filters(df, DatasetFilterRequest(drop_invalid_timestamps=True))
    assert len(out_valid_ts) == 5


def test_content_and_structural_filtering():
    df = _sample_chat_df()

    # Keyword include (all vs any) & exclude
    out_all, _ = apply_filters(df, DatasetFilterRequest(include_keywords=["project", "report"], include_mode="all"))
    assert len(out_all) == 2

    out_exc, _ = apply_filters(df, DatasetFilterRequest(exclude_keywords=["hmm"]))
    assert len(out_exc) == 4

    # Exact phrase
    out_ph, _ = apply_filters(df, DatasetFilterRequest(exact_phrase="sounds good"))
    assert len(out_ph) == 1

    # Expressions (whole-word)
    out_expr, _ = apply_filters(df, DatasetFilterRequest(expressions=["lol"]))
    assert len(out_expr) == 1

    # Emoji / URL / number filters
    out_em, _ = apply_filters(df, DatasetFilterRequest(require_emoji=True))
    assert len(out_em) == 2

    out_url, _ = apply_filters(df, DatasetFilterRequest(require_url=True))
    assert len(out_url) == 1

    out_num, _ = apply_filters(df, DatasetFilterRequest(require_number=True))
    assert len(out_num) == 1

    # Empty drop
    out_ne, _ = apply_filters(df, DatasetFilterRequest(exclude_empty=True))
    assert len(out_ne) == 5

    # Invalid regex raises ValueError cleanly
    with pytest.raises(ValueError):
        apply_filters(df, DatasetFilterRequest(search="[unclosed", use_regex=True))


def test_filtering_preserves_original_and_versions(runtime):
    proj = runtime.projects.create_project(ProjectCreate(name="lineage_proj"))
    df = _sample_chat_df()
    raw_ds = runtime.datasets.register_dataframe(
        proj.id, "raw_chat", df, "chat.csv", "csv",
        stage="raw", sender_field="sender", timestamp_field="timestamp",
    )
    assert raw_ds.stage == "raw" and raw_ds.version == 1
    assert raw_ds.metadata_summary.has_sender is True
    assert raw_ds.metadata_summary.invalid_timestamps == 1

    flt_ds = runtime.datasets.save_filtered_subset(
        raw_ds.id, "alice_only", DatasetFilterRequest(selected_participants=["Alice"])
    )
    assert flt_ds.stage == "filtered"
    assert flt_ds.version > raw_ds.version
    assert flt_ds.parent_dataset_id == raw_ds.id
    assert flt_ds.num_documents == 3

    # Original dataset untouched & lineage resolves cleanly
    assert len(runtime.datasets.load_dataframe(raw_ds.id)) == 6
    lineage = runtime.datasets.get_lineage(flt_ds.id)
    assert [d.id for d in lineage] == [raw_ds.id, flt_ds.id]
    assert runtime.datasets.get_root_dataset(flt_ds.id).id == raw_ds.id
