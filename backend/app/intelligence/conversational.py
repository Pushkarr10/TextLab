"""Strictly statistical conversational metrics (no psychological or intent inference)."""
from __future__ import annotations

from typing import Any

import pandas as pd

from backend.app.datasets.filtering import parse_timestamp_series
from backend.app.intelligence.emojis import has_emoji


def analyze_conversational(
    df: pd.DataFrame,
    text_col: str = "text",
    sender_col: str | None = "sender",
    timestamp_col: str | None = "timestamp",
    response_max_minutes: float = 720.0,
) -> dict[str, Any]:
    """Compute participant, turn-taking, question, and response-gap statistics.

    Response-time definition: elapsed minutes between consecutive messages sent by
    *different* participants when the gap is > 0 and <= `response_max_minutes`.
    """
    has_sender = bool(sender_col and sender_col in df.columns)
    if df.empty or not has_sender or text_col not in df.columns:
        return {
            "available": False,
            "reason": "Requires a mapped participant/sender column.",
        }

    work = df.copy()
    work["_sender"] = work[sender_col].fillna("(Unknown)").astype(str)
    work["_text"] = work[text_col].fillna("").astype(str)
    work["_words"] = work["_text"].str.split().str.len()
    work["_is_question"] = work["_text"].str.contains(r"\?", regex=True, na=False)
    work["_has_emoji"] = work["_text"].map(has_emoji)

    total_msgs = len(work)
    total_words = int(work["_words"].sum())

    # Per-participant contribution
    grp = work.groupby("_sender", as_index=False).agg(
        messages=("_text", "count"),
        total_words=("_words", "sum"),
        avg_words=("_words", "mean"),
        questions=("_is_question", "sum"),
        emoji_messages=("_has_emoji", "sum"),
    )
    grp["message_share_pct"] = (grp["messages"] / total_msgs * 100.0).round(2) if total_msgs else 0.0
    grp["word_share_pct"] = (grp["total_words"] / total_words * 100.0).round(2) if total_words else 0.0
    grp["avg_words"] = grp["avg_words"].round(2)
    grp["question_rate_pct"] = (grp["questions"] / grp["messages"] * 100.0).round(2)
    grp["emoji_msg_rate_pct"] = (grp["emoji_messages"] / grp["messages"] * 100.0).round(2)
    grp = grp.rename(columns={"_sender": "participant"}).sort_values("messages", ascending=False)

    # Sort chronologically if timestamps exist, otherwise keep row order
    has_ts = False
    ts_series = None
    if timestamp_col and timestamp_col in work.columns:
        ts_series = parse_timestamp_series(work[timestamp_col])
        if ts_series.notna().any():
            has_ts = True
            work["_ts"] = ts_series
            work = work.sort_values("_ts", na_position="last").reset_index(drop=True)

    # Alternation & consecutive message runs
    senders_seq = work["_sender"].tolist()
    alternations = 0
    runs: dict[str, list[int]] = {}
    if senders_seq:
        cur = senders_seq[0]
        cur_len = 1
        for nxt in senders_seq[1:]:
            if nxt == cur:
                cur_len += 1
            else:
                alternations += 1
                runs.setdefault(cur, []).append(cur_len)
                cur = nxt
                cur_len = 1
        runs.setdefault(cur, []).append(cur_len)

    alternation_rate = round(alternations / max(1, len(senders_seq) - 1) * 100.0, 2) if len(senders_seq) > 1 else 0.0
    run_stats = [
        {
            "participant": p,
            "avg_consecutive": round(sum(lens) / len(lens), 2),
            "max_consecutive": int(max(lens)),
            "turns": len(lens),
        }
        for p, lens in sorted(runs.items())
    ]

    # Response times & inter-message gaps
    inter_msg_gaps_min: list[float] = []
    response_times_by_sender: dict[str, list[float]] = {}
    if has_ts:
        valid_work = work[work["_ts"].notna()].reset_index(drop=True)
        for i in range(1, len(valid_work)):
            delta_min = (valid_work.loc[i, "_ts"] - valid_work.loc[i - 1, "_ts"]).total_seconds() / 60.0
            if delta_min < 0:
                continue
            inter_msg_gaps_min.append(delta_min)
            if (
                valid_work.loc[i, "_sender"] != valid_work.loc[i - 1, "_sender"]
                and 0 <= delta_min <= response_max_minutes
            ):
                s = valid_work.loc[i, "_sender"]
                response_times_by_sender.setdefault(s, []).append(delta_min)

    response_summary = []
    for p, vals in sorted(response_times_by_sender.items()):
        sr = pd.Series(vals)
        response_summary.append(
            {
                "participant": p,
                "replies_counted": len(vals),
                "median_minutes": round(float(sr.median()), 2),
                "mean_minutes": round(float(sr.mean()), 2),
                "p90_minutes": round(float(sr.quantile(0.9)), 2),
            }
        )

    gap_summary = None
    if inter_msg_gaps_min:
        gs = pd.Series(inter_msg_gaps_min)
        gap_summary = {
            "median_minutes": round(float(gs.median()), 2),
            "mean_minutes": round(float(gs.mean()), 2),
            "max_minutes": round(float(gs.max()), 2),
        }

    total_questions = int(work["_is_question"].sum())

    return {
        "available": True,
        "has_timestamps": has_ts,
        "response_definition": (
            f"Time elapsed between consecutive messages from different participants, "
            f"capped at {response_max_minutes:.0f} minutes."
        ),
        "total_questions": total_questions,
        "question_rate_pct": round((total_questions / total_msgs) * 100.0, 2) if total_msgs else 0.0,
        "alternations": alternations,
        "alternation_rate_pct": alternation_rate,
        "participants": grp.to_dict(orient="records"),
        "consecutive_runs": run_stats,
        "response_times": response_summary,
        "response_samples": {p: vals[:1000] for p, vals in response_times_by_sender.items()},
        "inter_message_gaps": gap_summary,
    }
