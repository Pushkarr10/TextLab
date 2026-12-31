"""Custom expression tracking (e.g. hmm, hmmm, hm, okay, yeah, lol) with explicit grouping."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from backend.app.datasets.filtering import parse_timestamp_series


def _build_pattern(expr: str, case_sensitive: bool, whole_word: bool) -> re.Pattern[str]:
    flags = 0 if case_sensitive else re.IGNORECASE
    escaped = re.escape(expr)
    if whole_word and re.match(r"^[A-Za-z0-9_]", expr) and re.search(r"[A-Za-z0-9_]$", expr):
        return re.compile(rf"\b{escaped}\b", flags)
    return re.compile(escaped, flags)


def track_expressions(
    df: pd.DataFrame,
    expressions: list[str],
    text_col: str = "text",
    sender_col: str | None = "sender",
    timestamp_col: str | None = "timestamp",
    case_sensitive: bool = False,
    whole_word: bool = True,
    group_variants: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Track each expression separately unless explicitly mapped in `group_variants`."""
    cleaned = [e.strip() for e in expressions if e and e.strip()]
    if df.empty or text_col not in df.columns or not cleaned:
        return {"summary": [], "by_participant": [], "timeline": [], "matching_indices": {}}

    texts = df[text_col].fillna("").astype(str).tolist()
    has_sender = bool(sender_col and sender_col in df.columns)
    senders = df[sender_col].fillna("(Unknown)").astype(str).tolist() if has_sender else None

    ts_periods: list[str | None] | None = None
    if timestamp_col and timestamp_col in df.columns:
        ts = parse_timestamp_series(df[timestamp_col])
        ts_periods = [p.strftime("%Y-%m") if pd.notna(p) else None for p in ts]

    # Map each raw expression to its label (explicit group only; never auto-merged)
    labels_by_expr: dict[str, str] = {}
    for expr in cleaned:
        lbl = expr
        if group_variants:
            for k, v in group_variants.items():
                if (k == expr) if case_sensitive else (k.lower() == expr.lower()):
                    lbl = v
                    break
        labels_by_expr[expr] = lbl

    # Compile patterns per expression
    label_counts: dict[str, int] = {}
    label_msg_hits: dict[str, set[int]] = {}
    label_part_counts: dict[str, dict[str, int]] = {}
    label_period_counts: dict[str, dict[str, int]] = {}

    for expr in cleaned:
        lbl = labels_by_expr[expr]
        label_counts.setdefault(lbl, 0)
        label_msg_hits.setdefault(lbl, set())
        label_part_counts.setdefault(lbl, {})
        label_period_counts.setdefault(lbl, {})

        pat = _build_pattern(expr, case_sensitive=case_sensitive, whole_word=whole_word)
        for row_pos, doc in enumerate(texts):
            hits = len(pat.findall(doc))
            if hits > 0:
                label_counts[lbl] += hits
                label_msg_hits[lbl].add(row_pos)
                if senders is not None:
                    s = senders[row_pos]
                    label_part_counts[lbl][s] = label_part_counts[lbl].get(s, 0) + hits
                if ts_periods is not None and ts_periods[row_pos] is not None:
                    pr = ts_periods[row_pos]
                    assert pr is not None
                    label_period_counts[lbl][pr] = label_period_counts[lbl].get(pr, 0) + hits

    total_msgs = len(texts)
    summary = []
    by_participant = []
    timeline = []
    matching_indices: dict[str, list[int]] = {}

    for lbl in label_counts:
        occ = label_counts[lbl]
        msg_pos = sorted(label_msg_hits[lbl])
        matching_indices[lbl] = [int(df.index[p]) for p in msg_pos[:500]]
        summary.append(
            {
                "expression": lbl,
                "total_occurrences": int(occ),
                "messages_containing": len(msg_pos),
                "pct_of_messages": round((len(msg_pos) / total_msgs) * 100.0, 2) if total_msgs else 0.0,
            }
        )
        for p, cnt in sorted(label_part_counts[lbl].items()):
            by_participant.append({"expression": lbl, "participant": p, "count": int(cnt)})
        for pr, cnt in sorted(label_period_counts[lbl].items()):
            timeline.append({"expression": lbl, "period": pr, "count": int(cnt)})

    summary.sort(key=lambda r: r["total_occurrences"], reverse=True)
    return {
        "summary": summary,
        "by_participant": by_participant,
        "timeline": timeline,
        "matching_indices": matching_indices,
    }
