"""Real dataset statistics and filtering computed directly from DataFrames."""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from backend.app.models.schemas import DatasetFilterRequest, DatasetStats

TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def compute_dataset_stats(
    df: pd.DataFrame,
    text_col: str = "text",
    top_n_words: int = 30,
) -> DatasetStats:
    if df is None or df.empty or text_col not in df.columns:
        return DatasetStats()

    raw_series = df[text_col]
    missing_values = int(raw_series.isna().sum())
    texts = raw_series.fillna("").astype(str)
    stripped = texts.str.strip()

    total_docs = len(texts)
    empty_docs = int((stripped == "").sum())
    non_empty = stripped[stripped != ""]
    duplicate_docs = int(non_empty.duplicated(keep="first").sum())
    dup_rate = round((duplicate_docs / total_docs) * 100.0, 2) if total_docs else 0.0

    char_lens = texts.str.len()
    word_lens = texts.str.split().str.len()

    vocab: Counter[str] = Counter()
    # Cap token counting sample for very large corpora to keep explorer responsive
    sample_texts = texts if total_docs <= 25_000 else texts.iloc[:25_000]
    for doc in sample_texts:
        if doc:
            vocab.update(t.lower() for t in TOKEN_RE.findall(doc))

    top_words = [{"word": w, "count": int(c)} for w, c in vocab.most_common(top_n_words)]

    return DatasetStats(
        total_documents=total_docs,
        empty_documents=empty_docs,
        duplicate_documents=duplicate_docs,
        duplicate_rate=dup_rate,
        missing_values=missing_values,
        avg_char_count=round(float(char_lens.mean()), 2),
        avg_word_count=round(float(word_lens.mean()), 2),
        min_char_count=int(char_lens.min()),
        max_char_count=int(char_lens.max()),
        min_word_count=int(word_lens.min()),
        max_word_count=int(word_lens.max()),
        unique_vocab_estimate=len(vocab),
        top_words=top_words,
    )


def apply_dataset_filter(
    df: pd.DataFrame,
    flt: DatasetFilterRequest,
    text_col: str = "text",
) -> pd.DataFrame:
    """Filter a DataFrame without mutating the source DataFrame."""
    if df.empty or text_col not in df.columns:
        return df.copy()

    out = df.copy()
    texts = out[text_col].fillna("").astype(str)
    mask = pd.Series(True, index=out.index)

    if flt.exclude_empty:
        mask &= texts.str.strip() != ""

    if flt.exclude_duplicates:
        mask &= ~texts.str.strip().duplicated(keep="first")

    char_lens = texts.str.len()
    word_lens = texts.str.split().str.len()

    if flt.min_chars is not None:
        mask &= char_lens >= flt.min_chars
    if flt.max_chars is not None:
        mask &= char_lens <= flt.max_chars
    if flt.min_words is not None:
        mask &= word_lens >= flt.min_words
    if flt.max_words is not None:
        mask &= word_lens <= flt.max_words

    if flt.search:
        if flt.use_regex:
            try:
                mask &= texts.str.contains(
                    flt.search, case=flt.case_sensitive, regex=True, na=False
                )
            except re.error as exc:
                raise ValueError(f"Invalid regular expression: {exc}") from exc
        else:
            mask &= texts.str.contains(
                flt.search, case=flt.case_sensitive, regex=False, na=False
            )

    if flt.exclude_indices:
        drop_set = set(flt.exclude_indices)
        mask &= ~out.index.isin(drop_set)

    return out.loc[mask].copy()
