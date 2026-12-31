"""Tests for configurable text preprocessing pipeline and reproducibility."""
from __future__ import annotations

import pandas as pd

from backend.app.models.schemas import PreprocessingConfig
from backend.app.preprocessing.pipeline import run_preprocessing


def test_preprocessing_operations_and_diff_tracking():
    df = pd.DataFrame(
        {
            "doc_id": ["1", "2", "3"],
            "text": [
                "<p>Hello!!! Visit https://example.com in 2025 😊</p>",
                "The running runners run quickly",
                "   ",
            ],
        }
    )
    cfg = PreprocessingConfig(
        lowercase=True,
        normalize_whitespace=True,
        remove_html=True,
        url_mode="remove",
        number_mode="replace",
        emoji_mode="remove",
        remove_punctuation=True,
        remove_stopwords=True,
        tokenize=True,
        stemming=True,
        drop_empty_after=True,
    )
    out_df, report = run_preprocessing(df, cfg)
    assert report["original_count"] == 3
    assert report["processed_count"] == 2
    assert report["removed_count"] == 1
    assert report["changed_count"] >= 2
    assert "original_text" in out_df.columns
    assert "tokens" in out_df.columns
    assert "https://example.com" not in out_df.iloc[0]["text"]
    assert "<p>" not in out_df.iloc[0]["text"]
    assert "😊" not in out_df.iloc[0]["text"]
    # Original input DataFrame must remain unmodified
    assert "<p>" in df.iloc[0]["text"]
