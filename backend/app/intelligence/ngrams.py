"""Configurable n-gram analysis with participant comparison and temporal trend tracking."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

import pandas as pd

from backend.app.datasets.filtering import parse_timestamp_series
from backend.app.intelligence.vocabulary import get_stopwords

TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def _extract_ngrams(tokens: list[str], n: int) -> list[str]:
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def analyze_ngrams(
    df: pd.DataFrame,
    n: int = 2,
    text_col: str = "text",
    sender_col: str | None = "sender",
    timestamp_col: str | None = "timestamp",
    top_k: int = 25,
    remove_stopwords: bool = False,
    tracked_ngram: str | None = None,
) -> dict[str, Any]:
    n = max(1, min(6, int(n)))
    if df.empty or text_col not in df.columns:
        return {"n": n, "total_ngrams": 0, "unique_ngrams": 0, "top": [], "by_participant": [], "timeline": []}

    sw = get_stopwords() if remove_stopwords else set()
    overall: Counter[str] = Counter()
    has_sender = bool(sender_col and sender_col in df.columns)
    by_p: dict[str, Counter[str]] = {}
    senders = df[sender_col].fillna("(Unknown)").astype(str).tolist() if has_sender else None

    target_ng = (tracked_ngram or "").strip().lower()
    per_row_target: list[int] = []

    texts = df[text_col].fillna("").astype(str).tolist()
    for idx, doc in enumerate(texts):
        toks = [t.lower().strip("'") for t in TOKEN_RE.findall(doc)]
        toks = [t for t in toks if t and (not remove_stopwords or t not in sw)]
        ngs = _extract_ngrams(toks, n)
        overall.update(ngs)
        if senders is not None:
            by_p.setdefault(senders[idx], Counter()).update(ngs)
        if target_ng:
            per_row_target.append(sum(1 for g in ngs if g == target_ng))

    top_rows = [{"ngram": g, "count": int(c)} for g, c in overall.most_common(top_k)]

    # Participant breakdown for top 10 n-grams
    participant_rows: list[dict[str, Any]] = []
    if senders is not None and top_rows:
        focus = [r["ngram"] for r in top_rows[:10]]
        for p, counter in sorted(by_p.items()):
            for ng in focus:
                cnt = int(counter.get(ng, 0))
                if cnt > 0:
                    participant_rows.append({"participant": p, "ngram": ng, "count": cnt})

    # Temporal trend for selected n-gram (defaults to #1 n-gram if none supplied)
    trend_target = target_ng or (top_rows[0]["ngram"] if top_rows else "")
    timeline: list[dict[str, Any]] = []
    if trend_target and timestamp_col and timestamp_col in df.columns:
        if not per_row_target:
            per_row_target = []
            for doc in texts:
                toks = [t.lower().strip("'") for t in TOKEN_RE.findall(doc)]
                toks = [t for t in toks if t and (not remove_stopwords or t not in sw)]
                per_row_target.append(sum(1 for g in _extract_ngrams(toks, n) if g == trend_target))
        ts = parse_timestamp_series(df[timestamp_col])
        valid = ts.notna()
        if valid.any():
            tmp = pd.DataFrame(
                {
                    "period": ts[valid].dt.to_period("M").astype(str),
                    "count": [per_row_target[i] for i in df.index.get_indexer(df.index[valid])],
                }
            )
            timeline = tmp.groupby("period", as_index=False)["count"].sum().sort_values("period").to_dict(orient="records")

    return {
        "n": n,
        "total_ngrams": int(sum(overall.values())),
        "unique_ngrams": len(overall),
        "top": top_rows,
        "by_participant": participant_rows,
        "tracked_ngram": trend_target,
        "timeline": timeline,
    }
