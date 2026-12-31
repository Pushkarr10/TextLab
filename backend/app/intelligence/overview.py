"""Overview statistics for the currently selected dataset."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

import pandas as pd

from backend.app.datasets.filtering import parse_timestamp_series

TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def compute_overview(
    df: pd.DataFrame,
    text_col: str = "text",
    sender_col: str | None = "sender",
    timestamp_col: str | None = "timestamp",
) -> dict[str, Any]:
    if df is None or df.empty or text_col not in df.columns:
        return {
            "total_documents": 0,
            "total_characters": 0,
            "total_words": 0,
            "avg_words_per_doc": 0.0,
            "median_words_per_doc": 0.0,
            "avg_chars_per_doc": 0.0,
            "median_chars_per_doc": 0.0,
            "min_words": 0,
            "max_words": 0,
            "min_chars": 0,
            "max_chars": 0,
            "unique_vocab_size": 0,
            "empty_documents": 0,
            "duplicate_documents": 0,
            "duplicate_rate_pct": 0.0,
            "missing_values": 0,
            "unique_participants": 0,
            "has_sender": False,
            "has_timestamp": False,
            "date_min": None,
            "date_max": None,
            "valid_timestamps": 0,
            "invalid_timestamps": 0,
        }

    raw = df[text_col]
    missing_values = int(raw.isna().sum())
    texts = raw.fillna("").astype(str)
    stripped = texts.str.strip()

    total_docs = len(texts)
    empty_docs = int((stripped == "").sum())
    non_empty = stripped[stripped != ""]
    dup_docs = int(non_empty.duplicated(keep="first").sum())

    char_lens = texts.str.len()
    word_lens = texts.str.split().str.len()

    vocab: Counter[str] = Counter()
    sample = texts if total_docs <= 40_000 else texts.iloc[:40_000]
    for doc in sample:
        if doc:
            vocab.update(t.lower() for t in TOKEN_RE.findall(doc))

    has_sender = bool(sender_col and sender_col in df.columns)
    unique_participants = (
        int(df[sender_col].fillna("(Unknown)").astype(str).nunique()) if has_sender else 0
    )

    has_ts = False
    valid_ts = 0
    invalid_ts = 0
    date_min = None
    date_max = None
    if timestamp_col and timestamp_col in df.columns:
        ts = parse_timestamp_series(df[timestamp_col])
        valid_mask = ts.notna()
        valid_ts = int(valid_mask.sum())
        invalid_ts = int((~valid_mask).sum())
        if valid_ts > 0:
            has_ts = True
            date_min = ts[valid_mask].min().isoformat(sep=" ", timespec="seconds")
            date_max = ts[valid_mask].max().isoformat(sep=" ", timespec="seconds")

    return {
        "total_documents": total_docs,
        "total_characters": int(char_lens.sum()),
        "total_words": int(word_lens.sum()),
        "avg_words_per_doc": round(float(word_lens.mean()), 2),
        "median_words_per_doc": round(float(word_lens.median()), 2),
        "avg_chars_per_doc": round(float(char_lens.mean()), 2),
        "median_chars_per_doc": round(float(char_lens.median()), 2),
        "min_words": int(word_lens.min()),
        "max_words": int(word_lens.max()),
        "min_chars": int(char_lens.min()),
        "max_chars": int(char_lens.max()),
        "unique_vocab_size": len(vocab),
        "empty_documents": empty_docs,
        "duplicate_documents": dup_docs,
        "duplicate_rate_pct": round((dup_docs / total_docs) * 100.0, 2) if total_docs else 0.0,
        "missing_values": missing_values,
        "unique_participants": unique_participants,
        "has_sender": has_sender,
        "has_timestamp": has_ts,
        "date_min": date_min,
        "date_max": date_max,
        "valid_timestamps": valid_ts,
        "invalid_timestamps": invalid_ts,
    }
