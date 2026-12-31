"""Unicode-aware emoji detection & analysis using grapheme clusters (zero extra deps)."""
from __future__ import annotations

import math
import unicodedata
from collections import Counter
from typing import Any

import pandas as pd
import regex

# Grapheme cluster regex handles ZWJ families, skin-tone modifiers, flags & variation selectors
_GRAPHEME_RE = regex.compile(r"\X")

_KEYCAP_SET = frozenset("0123456789#*")


def _is_emoji_codepoint(cp: int) -> bool:
    return (
        0x1F300 <= cp <= 0x1FAFF   # Misc symbols, pictographs, emoticons, transport, extended
        or 0x1F000 <= cp <= 0x1F2FF # Mahjong, dominoes, enclosed
        or 0x2600 <= cp <= 0x27BF   # Misc symbols & dingbats
        or 0x2300 <= cp <= 0x23FF   # Misc technical (watches, hourglass)
        or 0x2B00 <= cp <= 0x2BFF   # Arrows & stars
        or cp in (0x203C, 0x2049, 0x2122, 0x2139, 0x21A9, 0x21AA, 0x25AA, 0x25AB, 0x25B6, 0x25C0, 0x25FB, 0x25FC, 0x25FD, 0x25FE, 0x3030, 0x303D, 0x3297, 0x3299)
    )


def _is_regional_indicator(cp: int) -> bool:
    return 0x1F1E6 <= cp <= 0x1F1FF


def _is_emoji_cluster(cluster: str) -> bool:
    if not cluster:
        return False
    # Regional indicator flag pair (e.g. U+1F1EE U+1F1F3)
    if len(cluster) >= 2 and all(_is_regional_indicator(ord(c)) for c in cluster[:2]):
        return True
    # Keycap sequence (e.g. 1️⃣, #️⃣)
    if "\u20E3" in cluster and cluster[0] in _KEYCAP_SET:
        return True
    # Check codepoints ignoring plain ASCII digits/letters unless marked with FE0F/ZWJ
    has_vs16 = "\uFE0F" in cluster
    has_zwj = "\u200D" in cluster
    for ch in cluster:
        cp = ord(ch)
        if _is_emoji_codepoint(cp):
            # Exclude bare text-presentation symbols like plain arrows unless pictographic or VS16
            cat = unicodedata.category(ch)
            if cat == "So" or has_vs16 or has_zwj or cp >= 0x1F300:
                return True
    return False


def extract_emojis(text: str) -> list[str]:
    """Return every Unicode emoji grapheme cluster occurring in `text` (preserving order)."""
    if not text:
        return []
    # Fast ASCII skip
    if text.isascii():
        return []
    return [g for g in _GRAPHEME_RE.findall(text) if _is_emoji_cluster(g)]


def has_emoji(text: str) -> bool:
    if not text or text.isascii():
        return False
    for g in _GRAPHEME_RE.findall(text):
        if _is_emoji_cluster(g):
            return True
    return False


def _shannon_entropy(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return round(-sum((c / total) * math.log2(c / total) for c in counts.values()), 3)


def analyze_emojis(
    df: pd.DataFrame,
    text_col: str = "text",
    sender_col: str | None = "sender",
    timestamp_col: str | None = "timestamp",
    top_n: int = 30,
) -> dict[str, Any]:
    if df.empty or text_col not in df.columns:
        return {
            "total_occurrences": 0,
            "unique_emojis": 0,
            "messages_with_emoji": 0,
            "multi_emoji_messages": 0,
            "emoji_to_message_ratio": 0.0,
            "emoji_to_word_ratio": 0.0,
            "emoji_diversity_ratio": 0.0,
            "emoji_entropy": 0.0,
            "top_emojis": [],
            "per_participant": [],
            "timeline": [],
        }

    texts = df[text_col].fillna("").astype(str)
    total_msgs = len(texts)
    total_words = int(texts.str.split().str.len().sum())

    overall: Counter[str] = Counter()
    msgs_with = 0
    multi_msgs = 0
    per_row_counts: list[int] = []

    has_sender = bool(sender_col and sender_col in df.columns)
    participant_counters: dict[str, Counter[str]] = {}
    participant_msg_totals: Counter[str] = Counter()

    senders = df[sender_col].fillna("(Unknown)").astype(str).tolist() if has_sender else None

    for idx, txt in enumerate(texts.tolist()):
        ems = extract_emojis(txt)
        n = len(ems)
        per_row_counts.append(n)
        if n > 0:
            msgs_with += 1
            overall.update(ems)
        if n >= 2:
            multi_msgs += 1
        if senders is not None:
            s = senders[idx]
            participant_msg_totals[s] += 1
            if ems:
                participant_counters.setdefault(s, Counter()).update(ems)
            else:
                participant_counters.setdefault(s, Counter())

    total_occ = int(sum(overall.values()))
    unique_count = len(overall)

    per_participant = []
    if senders is not None:
        for p, pcount in sorted(participant_msg_totals.items(), key=lambda x: x[0]):
            c = participant_counters.get(p, Counter())
            tot_p_em = int(sum(c.values()))
            per_participant.append(
                {
                    "participant": p,
                    "messages": int(pcount),
                    "total_emojis": tot_p_em,
                    "unique_emojis": len(c),
                    "emojis_per_message": round(tot_p_em / pcount, 3) if pcount else 0.0,
                    "top_emojis": " ".join(e for e, _ in c.most_common(5)),
                }
            )
        per_participant.sort(key=lambda r: r["total_emojis"], reverse=True)

    timeline: list[dict[str, Any]] = []
    if timestamp_col and timestamp_col in df.columns:
        ts = pd.to_datetime(df[timestamp_col], errors="coerce", format="mixed")
        valid_mask = ts.notna()
        if valid_mask.any():
            tmp = pd.DataFrame(
                {"period": ts[valid_mask].dt.to_period("M").astype(str), "emojis": [per_row_counts[i] for i in df.index.get_indexer(df.index[valid_mask])]}
            )
            grouped = tmp.groupby("period", as_index=False)["emojis"].sum().sort_values("period")
            timeline = grouped.to_dict(orient="records")

    return {
        "total_occurrences": total_occ,
        "unique_emojis": unique_count,
        "messages_with_emoji": msgs_with,
        "multi_emoji_messages": multi_msgs,
        "emoji_to_message_ratio": round(total_occ / total_msgs, 3) if total_msgs else 0.0,
        "emoji_to_word_ratio": round(total_occ / total_words, 4) if total_words else 0.0,
        "emoji_diversity_ratio": round(unique_count / total_occ, 3) if total_occ else 0.0,
        "emoji_entropy": _shannon_entropy(overall),
        "top_emojis": [
            {"emoji": e, "count": int(c), "share_pct": round((c / total_occ) * 100.0, 2) if total_occ else 0.0}
            for e, c in overall.most_common(top_n)
        ],
        "per_participant": per_participant,
        "timeline": timeline,
    }
