"""Word, vocabulary, character frequency, and configurable stopword analysis."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

import pandas as pd

TOKEN_RE = re.compile(r"[A-Za-z0-9']+")

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "a", "an", "to", "of", "in", "is", "it", "for", "on", "that",
        "this", "with", "as", "are", "was", "were", "be", "by", "at", "from", "or",
        "not", "but", "have", "has", "had", "they", "their", "them", "we", "our",
        "you", "your", "i", "me", "my", "he", "him", "his", "she", "her", "its",
        "do", "does", "did", "so", "if", "no", "yes", "can", "will", "just", "all",
        "been", "being", "about", "into", "out", "up", "down", "more", "some", "also",
        "very", "than", "then", "there", "here", "what", "when", "where", "which",
        "who", "how", "why", "would", "could", "should", "am", "im", "i'm", "it's",
        "don't", "can't", "won't", "that's", "didn't", "doesn't", "isn't", "aren't",
    }
)


def get_stopwords(extra: list[str] | None = None) -> set[str]:
    base = set(DEFAULT_STOPWORDS)
    try:
        from nltk.corpus import stopwords as nltk_sw
        base.update(w.lower() for w in nltk_sw.words("english"))
    except Exception:
        pass
    if extra:
        base.update(w.strip().lower() for w in extra if w.strip())
    return base


def analyze_vocabulary(
    df: pd.DataFrame,
    text_col: str = "text",
    top_n: int = 20,
    min_word_len: int = 1,
    custom_stopwords: list[str] | None = None,
) -> dict[str, Any]:
    if df.empty or text_col not in df.columns:
        return {
            "total_tokens_raw": 0,
            "unique_words_raw": 0,
            "total_tokens_filtered": 0,
            "unique_words_filtered": 0,
            "type_token_ratio_raw": 0.0,
            "type_token_ratio_filtered": 0.0,
            "avg_word_length": 0.0,
            "top_raw": [],
            "top_filtered": [],
            "least_frequent": [],
            "word_length_distribution": [],
            "char_frequency": [],
            "stopword_count_used": 0,
        }

    sw = get_stopwords(custom_stopwords)
    raw_counts: Counter[str] = Counter()
    filt_counts: Counter[str] = Counter()
    word_len_counts: Counter[int] = Counter()
    char_counts: Counter[str] = Counter()
    total_chars_for_words = 0

    texts = df[text_col].fillna("").astype(str)
    sample = texts if len(texts) <= 40_000 else texts.iloc[:40_000]
    for doc in sample:
        if not doc:
            continue
        char_counts.update(ch for ch in doc.lower() if not ch.isspace())
        for tok in TOKEN_RE.findall(doc):
            w = tok.lower().strip("'")
            if len(w) < min_word_len:
                continue
            raw_counts[w] += 1
            word_len_counts[len(w)] += 1
            total_chars_for_words += len(w)
            if w not in sw:
                filt_counts[w] += 1

    tot_raw = int(sum(raw_counts.values()))
    uniq_raw = len(raw_counts)
    tot_filt = int(sum(filt_counts.values()))
    uniq_filt = len(filt_counts)

    # Least frequent (words appearing 1-2 times, sample up to top_n)
    least_items = sorted(raw_counts.items(), key=lambda x: (x[1], x[0]))[:top_n]

    return {
        "total_tokens_raw": tot_raw,
        "unique_words_raw": uniq_raw,
        "total_tokens_filtered": tot_filt,
        "unique_words_filtered": uniq_filt,
        "type_token_ratio_raw": round(uniq_raw / tot_raw, 4) if tot_raw else 0.0,
        "type_token_ratio_filtered": round(uniq_filt / tot_filt, 4) if tot_filt else 0.0,
        "avg_word_length": round(total_chars_for_words / tot_raw, 2) if tot_raw else 0.0,
        "top_raw": [{"word": w, "count": int(c)} for w, c in raw_counts.most_common(top_n)],
        "top_filtered": [{"word": w, "count": int(c)} for w, c in filt_counts.most_common(top_n)],
        "least_frequent": [{"word": w, "count": int(c)} for w, c in least_items],
        "word_length_distribution": [
            {"length": int(l), "count": int(c)} for l, c in sorted(word_len_counts.items()) if l <= 25
        ],
        "char_frequency": [{"char": ch, "count": int(c)} for ch, c in char_counts.most_common(30)],
        "stopword_count_used": len(sw),
    }
