"""Laboratory tracker: counts the number of 'm's in 'hmm...' variants against time."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Literal

import pandas as pd

from backend.app.datasets.filtering import parse_timestamp_series

GroupingMode = Literal["day", "week", "month"]
_FREQ_MAP = {"day": "D", "week": "W", "month": "M"}


def analyze_hmm_length_over_time(
    df: pd.DataFrame,
    text_col: str = "text",
    sender_col: str | None = "sender",
    timestamp_col: str | None = "timestamp",
    prefix: str = "h",
    repeat_char: str = "m",
    min_repeats: int = 1,
    grouping: GroupingMode = "week",
    max_scatter_points: int = 2000,
) -> dict[str, Any]:
    """Find every `\\b<prefix>(<repeat_char>{min_repeats,})\\b` match and track length over time.

    Defaults track `hm` (1), `hmm` (2), `hmmm` (3), `hmmmm` (4), ...
    """
    if df.empty or text_col not in df.columns:
        return {
            "available": False,
            "total_occurrences": 0,
            "unique_lengths": 0,
            "avg_m_count": 0.0,
            "max_m_count": 0,
            "distribution": [],
            "timeline": [],
            "scatter": [],
            "by_participant": [],
            "pattern": "",
        }

    p_clean = re.escape(prefix.strip() or "h")
    r_clean = re.escape((repeat_char.strip() or "m")[0])
    min_r = max(1, int(min_repeats))
    pat = re.compile(rf"\b{p_clean}({r_clean}{{{min_r},}})\b", re.IGNORECASE)

    has_sender = bool(sender_col and sender_col in df.columns)
    senders = df[sender_col].fillna("(Unknown)").astype(str).tolist() if has_sender else None

    ts_series = None
    has_ts = bool(timestamp_col and timestamp_col in df.columns)
    if has_ts:
        ts_parsed = parse_timestamp_series(df[timestamp_col])
        if ts_parsed.notna().any():
            ts_series = ts_parsed
        else:
            has_ts = False

    hits: list[dict[str, Any]] = []
    len_counts: Counter[int] = Counter()

    texts = df[text_col].fillna("").astype(str).tolist()
    for pos, txt in enumerate(texts):
        if not txt:
            continue
        found = list(pat.finditer(txt))
        if not found:
            continue
        sender = senders[pos] if senders is not None else "(All)"
        ts_val = ts_series.iloc[pos] if ts_series is not None else pd.NaT
        ts_iso = ts_val.isoformat(sep=" ", timespec="seconds") if pd.notna(ts_val) else None
        for m in found:
            m_len = len(m.group(1))
            len_counts[m_len] += 1
            hits.append(
                {
                    "timestamp": ts_val if pd.notna(ts_val) else None,
                    "timestamp_iso": ts_iso,
                    "sender": sender,
                    "m_count": m_len,
                    "token": m.group(0).lower(),
                    "snippet": txt.replace("\n", " ")[:120],
                }
            )

    if not hits:
        return {
            "available": True,
            "has_timestamps": has_ts,
            "total_occurrences": 0,
            "unique_lengths": 0,
            "avg_m_count": 0.0,
            "max_m_count": 0,
            "distribution": [],
            "timeline": [],
            "scatter": [],
            "by_participant": [],
            "pattern": pat.pattern,
        }

    hdf = pd.DataFrame(hits)
    avg_m = round(float(hdf["m_count"].mean()), 2)
    max_m = int(hdf["m_count"].max())

    distribution = [
        {
            "m_count": int(k),
            "label": f"{prefix}{repeat_char * k}",
            "occurrences": int(v),
        }
        for k, v in sorted(len_counts.items())
    ]

    by_participant: list[dict[str, Any]] = []
    if has_sender:
        pgrp = (
            hdf.groupby("sender", as_index=False)
            .agg(
                occurrences=("m_count", "count"),
                avg_m=("m_count", "mean"),
                median_m=("m_count", "median"),
                max_m=("m_count", "max"),
            )
            .sort_values("occurrences", ascending=False)
        )
        pgrp["avg_m"] = pgrp["avg_m"].round(2)
        pgrp["median_m"] = pgrp["median_m"].round(2)
        by_participant = pgrp.to_dict(orient="records")

    timeline: list[dict[str, Any]] = []
    scatter: list[dict[str, Any]] = []
    if has_ts:
        tdf = hdf[hdf["timestamp"].notna()].copy()
        if not tdf.empty:
            tdf["ts"] = pd.to_datetime(tdf["timestamp"])
            freq = _FREQ_MAP.get(grouping, "W")
            tdf["period"] = tdf["ts"].dt.to_period(freq).dt.start_time
            grp = (
                tdf.groupby("period", as_index=False)
                .agg(
                    occurrences=("m_count", "count"),
                    avg_m=("m_count", "mean"),
                    max_m=("m_count", "max"),
                    total_m=("m_count", "sum"),
                )
                .sort_values("period")
            )
            fmt = "%Y-%m-%d" if grouping in ("day", "week") else "%Y-%m"
            grp["period_str"] = grp["period"].dt.strftime(fmt)
            grp["avg_m"] = grp["avg_m"].round(2)
            timeline = grp[["period_str", "occurrences", "avg_m", "max_m", "total_m"]].to_dict(orient="records")

            sc = tdf.sort_values("ts").tail(max_scatter_points)
            scatter = sc[["timestamp_iso", "m_count", "sender", "token", "snippet"]].to_dict(orient="records")

    return {
        "available": True,
        "has_timestamps": has_ts,
        "total_occurrences": len(hdf),
        "unique_lengths": len(len_counts),
        "avg_m_count": avg_m,
        "max_m_count": max_m,
        "distribution": distribution,
        "timeline": timeline,
        "scatter": scatter,
        "by_participant": by_participant,
        "pattern": pat.pattern,
        "grouping": grouping,
    }
