"""Raw conversational TXT ingestion & configurable parsing module.

Primary design goals:
- Never assume TXT is already tabular/CSV.
- Support auto-detection + user-selectable parser profiles:
  * auto             — detects best format automatically
  * whatsapp_bracket — `[M/D/YY, H:MM:SS AM/PM] Sender: msg` and `[...] - [Call]`
  * whatsapp_dash    — `DD/MM/YYYY, HH:MM - Sender: msg` (standard Android exports)
  * timestamp_sender — `YYYY-MM-DD HH:MM:SS Sender: msg`
  * line_based       — one document per non-empty line
  * plain_document   — entire file as one document
- Preserve multiline continuations, Unicode, emojis, colons inside bodies,
  system/call/deleted/media records, and exact source line numbers.
- Never silently discard unparsed content.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import pandas as pd
from charset_normalizer import from_bytes

ParserProfile = Literal[
    "auto",
    "whatsapp_bracket",
    "whatsapp_dash",
    "timestamp_sender",
    "line_based",
    "plain_document",
]
DateOrder = Literal["auto", "mdy", "dmy"]

PARSER_PROFILES: dict[str, str] = {
    "auto": "Auto-detect format",
    "whatsapp_bracket": "WhatsApp Bracketed  ([M/D/YY, H:MM:SS AM/PM] Sender: text)",
    "whatsapp_dash": "WhatsApp Dash  (DD/MM/YYYY, HH:MM - Sender: text)",
    "timestamp_sender": "Timestamp + Sender  (YYYY-MM-DD HH:MM:SS Sender: text)",
    "line_based": "Line-based  (one record per line)",
    "plain_document": "Plain Document  (entire file as one record)",
}

# Invisible direction marks / BOM that appear in exported chat logs
_LEADING_STRIP = "\ufeff\u200e\u200f\u202a\u202b\u202c"

# [9/11/26, 8:47:28 AM] Sender: body   OR   [9/11/26, 8:47:28 AM] - [Call]
_WA_BRACKET_RE = re.compile(
    r"^\[(\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}(?::\d{2})?(?:[\s\u202f\u00a0]*[apAP][mM])?)\]\s*(?:-\s*)?(.*)$"
)

# 11/09/2026, 08:47 - Sender: body
_WA_DASH_RE = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}(?::\d{2})?(?:[\s\u202f\u00a0]*[apAP][mM])?)\s*-\s*(.*)$"
)

# 2026-09-11 08:47:28 [Alice]: body  OR  2026-09-11 08:47:28 - Alice: body
_ISO_SENDER_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}(?::\d{2})?)\s*(?:-\s*)?(?:\[([^\]]+)\]|([^:]+)):\s*(.*)$"
)

_DELETED_PATTERNS = (
    "this message was deleted",
    "you deleted this message",
    "message deleted",
)
_MEDIA_PATTERNS = (
    "<media omitted>",
    "image omitted",
    "video omitted",
    "audio omitted",
    "sticker omitted",
    "gif omitted",
    "document omitted",
    "media omitted",
)
_SYSTEM_HINTS = (
    "[system notification]",
    "messages and calls are end-to-end encrypted",
    "security code changed",
    "changed the subject",
    "changed this group",
    "added you",
    "left",
)


def decode_raw_bytes(raw: bytes, encoding: str = "auto") -> tuple[str, str]:
    """Decode raw bytes safely, returning `(text, detected_encoding)`."""
    if not raw:
        return "", "utf-8"
    if encoding and encoding != "auto":
        return raw.decode(encoding, errors="replace"), encoding
    try:
        return raw.decode("utf-8-sig"), "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
    except UnicodeDecodeError:
        best = from_bytes(raw).best()
        if best is not None:
            return str(best), best.encoding or "detected"
        return raw.decode("latin-1", errors="replace"), "latin-1"


def _infer_date_order(raw_timestamps: list[str], date_order: DateOrder = "auto") -> tuple[str, str]:
    """Return `(order_code, human_format)` where order_code is 'mdy' or 'dmy'."""
    if date_order in ("mdy", "dmy"):
        label = "M/D/YY (US)" if date_order == "mdy" else "D/M/YY (DMY)"
        return date_order, label

    first_gt_12 = 0
    second_gt_12 = 0
    for ts in raw_timestamps[:5000]:
        date_part = ts.split(",", 1)[0].split(" ", 1)[0]
        parts = date_part.split("/")
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            a, b = int(parts[0]), int(parts[1])
            if a > 12:
                first_gt_12 += 1
            if b > 12:
                second_gt_12 += 1

    if second_gt_12 > first_gt_12:
        return "mdy", "M/D/YY (month-first, auto-detected)"
    if first_gt_12 > second_gt_12:
        return "dmy", "D/M/YY (day-first, auto-detected)"
    return "dmy", "D/M/YY (ambiguous — selectable)"


def _parse_slash_timestamp(raw: str, order: str) -> tuple[str | None, bool]:
    """Parse slash-separated timestamps cleanly into ISO-8601 `YYYY-MM-DD HH:MM:SS`."""
    cleaned = raw.replace("\u202f", " ").replace("\u00a0", " ").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    has_ampm = bool(re.search(r"[apAP][mM]$", cleaned))
    has_sec = len(cleaned.split(":")) == 3

    d_fmt = "%m/%d" if order == "mdy" else "%d/%m"
    # Detect 2-digit vs 4-digit year
    date_part = cleaned.split(",", 1)[0].split(" ", 1)[0]
    y_part = date_part.split("/")[-1] if "/" in date_part else ""
    y_fmt = "%Y" if len(y_part) == 4 else "%y"
    sep = ", " if "," in cleaned else " "
    t_fmt = ("%I:%M:%S %p" if has_sec else "%I:%M %p") if has_ampm else ("%H:%M:%S" if has_sec else "%H:%M")

    # Normalize am/pm spacing & case
    if has_ampm:
        cleaned = re.sub(r"\s*([apAP][mM])$", lambda m: " " + m.group(1).upper(), cleaned)

    try:
        dt = datetime.strptime(cleaned, f"{d_fmt}/{y_fmt}{sep}{t_fmt}")
        return dt.strftime("%Y-%m-%d %H:%M:%S"), True
    except ValueError:
        try:
            dt2 = pd.to_datetime(cleaned, dayfirst=(order == "dmy"), errors="coerce")
            if pd.notna(dt2):
                return dt2.strftime("%Y-%m-%d %H:%M:%S"), True
        except Exception:
            pass
    return raw, False


def _classify_message_body(body: str) -> tuple[str, str]:
    """Classify a sender message body into `(record_type, parsing_status)`."""
    low = body.strip().lower()
    if any(p in low for p in _DELETED_PATTERNS):
        return "deleted", "deleted"
    if any(p in low for p in _MEDIA_PATTERNS):
        return "media", "media"
    return "message", "ok"


def _classify_system_body(body: str) -> tuple[str, str]:
    low = body.strip().lower()
    if low == "[call]" or "missed voice call" in low or "missed video call" in low or low.startswith("call "):
        return "call", "system"
    return "system", "system"


def detect_parser_profile(text: str) -> str:
    """Inspect the first 300 non-empty lines and pick the highest-matching profile."""
    lines = [ln.lstrip(_LEADING_STRIP) for ln in text.splitlines() if ln.strip()][:300]
    if not lines:
        return "plain_document"

    wa_b = sum(1 for ln in lines if _WA_BRACKET_RE.match(ln))
    wa_d = sum(1 for ln in lines if _WA_DASH_RE.match(ln))
    iso_s = sum(1 for ln in lines if _ISO_SENDER_RE.match(ln))

    best = max(
        (("whatsapp_bracket", wa_b), ("whatsapp_dash", wa_d), ("timestamp_sender", iso_s)),
        key=lambda x: x[1],
    )
    if best[1] >= max(2, int(len(lines) * 0.15)):
        return best[0]
    return "line_based" if len(lines) >= 2 else "plain_document"


@dataclass
class ParseResult:
    df: pd.DataFrame
    profile: str
    detected_profile: str
    encoding: str
    date_order: str
    timestamp_format_label: str
    total_lines: int
    total_records: int
    message_count: int
    call_count: int
    system_count: int
    deleted_count: int
    media_count: int
    multiline_count: int
    unparsed_count: int
    invalid_timestamp_count: int
    participants: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    raw_preview: list[str] = field(default_factory=list)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "detected_profile": self.detected_profile,
            "encoding": self.encoding,
            "date_order": self.date_order,
            "timestamp_format": self.timestamp_format_label,
            "total_lines": self.total_lines,
            "total_records": self.total_records,
            "message_count": self.message_count,
            "call_count": self.call_count,
            "system_count": self.system_count,
            "deleted_count": self.deleted_count,
            "media_count": self.media_count,
            "multiline_count": self.multiline_count,
            "unparsed_count": self.unparsed_count,
            "invalid_timestamp_count": self.invalid_timestamp_count,
            "participants": self.participants,
            "warnings_count": len(self.warnings),
            "warnings": self.warnings[:25],
        }


def _split_sender_and_body(rest: str) -> tuple[str | None, str]:
    """Split `Sender: message` safely while preserving colons inside message bodies."""
    if ": " not in rest:
        return None, rest.strip()
    sender, body = rest.split(": ", 1)
    sender_clean = sender.strip()
    # Guard against accidental colon in system lines (e.g. "Notice: ...")
    if not sender_clean or len(sender_clean) > 60 or any(h in rest.lower() for h in ("end-to-end encrypted",)):
        return None, rest.strip()
    return sender_clean, body


def parse_raw_text(
    raw_bytes: bytes,
    source_file: str = "chat.txt",
    profile: ParserProfile = "auto",
    date_order: DateOrder = "auto",
    encoding: str = "auto",
) -> ParseResult:
    """Parse raw conversational TXT bytes into a normalized internal message DataFrame."""
    text, used_encoding = decode_raw_bytes(raw_bytes, encoding=encoding)
    raw_lines = text.splitlines()
    detected_profile = detect_parser_profile(text)
    active_profile = detected_profile if profile == "auto" else profile
    raw_preview = raw_lines[:20]

    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    msg_idx = 0
    invalid_ts = 0

    def _next_id() -> str:
        nonlocal msg_idx
        msg_idx += 1
        return f"msg_{msg_idx}"

    if active_profile == "plain_document":
        records.append(
            {
                "doc_id": _next_id(),
                "message_id": f"msg_{msg_idx}",
                "timestamp": None,
                "sender": None,
                "text": text,
                "record_type": "message",
                "source_file": source_file,
                "source_line_start": 1,
                "source_line_end": max(1, len(raw_lines)),
                "parsing_status": "ok",
                "is_multiline": len(raw_lines) > 1,
            }
        )
        ts_label = "None (plain document)"
        used_order = "n/a"

    elif active_profile == "line_based":
        for line_no, ln in enumerate(raw_lines, start=1):
            clean_ln = ln.lstrip(_LEADING_STRIP)
            if not clean_ln.strip():
                continue
            mid = _next_id()
            records.append(
                {
                    "doc_id": mid,
                    "message_id": mid,
                    "timestamp": None,
                    "sender": None,
                    "text": clean_ln,
                    "record_type": "message",
                    "source_file": source_file,
                    "source_line_start": line_no,
                    "source_line_end": line_no,
                    "parsing_status": "ok",
                    "is_multiline": False,
                }
            )
        ts_label = "None (line-based)"
        used_order = "n/a"

    elif active_profile in ("whatsapp_bracket", "whatsapp_dash"):
        pat = _WA_BRACKET_RE if active_profile == "whatsapp_bracket" else _WA_DASH_RE

        # First pass collects timestamp strings to infer M/D vs D/M accurately
        raw_ts_samples: list[str] = []
        for ln in raw_lines:
            m = pat.match(ln.lstrip(_LEADING_STRIP))
            if m:
                raw_ts_samples.append(m.group(1))
        used_order, ts_label = _infer_date_order(raw_ts_samples, date_order=date_order)

        for line_no, orig_ln in enumerate(raw_lines, start=1):
            clean_ln = orig_ln.lstrip(_LEADING_STRIP)
            m = pat.match(clean_ln)
            if m:
                ts_raw, rest = m.group(1), m.group(2)
                iso_ts, ok_ts = _parse_slash_timestamp(ts_raw, used_order)
                if not ok_ts:
                    invalid_ts += 1
                    if len(warnings) < 25:
                        warnings.append(f"Line {line_no}: could not parse timestamp '{ts_raw}'")

                sender, body = _split_sender_and_body(rest)
                if sender is not None:
                    rec_type, p_status = _classify_message_body(body)
                else:
                    rec_type, p_status = _classify_system_body(body)

                mid = _next_id()
                records.append(
                    {
                        "doc_id": mid,
                        "message_id": mid,
                        "timestamp": iso_ts,
                        "sender": sender,
                        "text": body,
                        "record_type": rec_type,
                        "source_file": source_file,
                        "source_line_start": line_no,
                        "source_line_end": line_no,
                        "parsing_status": p_status if ok_ts else "warning_timestamp",
                        "is_multiline": False,
                    }
                )
            else:
                # Continuation line vs orphan header/unparsed line
                if not clean_ln.strip():
                    # Preserve blank line inside an ongoing regular message
                    if records and records[-1]["record_type"] == "message":
                        records[-1]["text"] += "\n"
                        records[-1]["source_line_end"] = line_no
                        records[-1]["is_multiline"] = True
                        if records[-1]["parsing_status"] == "ok":
                            records[-1]["parsing_status"] = "multiline"
                    continue

                if records and records[-1]["record_type"] in ("message", "deleted", "media"):
                    records[-1]["text"] += "\n" + clean_ln
                    records[-1]["source_line_end"] = line_no
                    records[-1]["is_multiline"] = True
                    if records[-1]["parsing_status"] == "ok":
                        records[-1]["parsing_status"] = "multiline"
                else:
                    # Header notice or unparsed orphan line — never silently discard
                    low = clean_ln.lower()
                    is_sys = any(h in low for h in _SYSTEM_HINTS)
                    rec_type = "system" if is_sys else "unparsed"
                    p_status = "system" if is_sys else "unparsed"
                    if not is_sys and len(warnings) < 25:
                        warnings.append(f"Line {line_no}: unparsed record preserved")
                    mid = _next_id()
                    records.append(
                        {
                            "doc_id": mid,
                            "message_id": mid,
                            "timestamp": None,
                            "sender": None,
                            "text": clean_ln,
                            "record_type": rec_type,
                            "source_file": source_file,
                            "source_line_start": line_no,
                            "source_line_end": line_no,
                            "parsing_status": p_status,
                            "is_multiline": False,
                        }
                    )

    else:  # timestamp_sender
        used_order = "iso"
        ts_label = "YYYY-MM-DD HH:MM(:SS)"
        for line_no, orig_ln in enumerate(raw_lines, start=1):
            clean_ln = orig_ln.lstrip(_LEADING_STRIP)
            m = _ISO_SENDER_RE.match(clean_ln)
            if m:
                ts_raw = m.group(1).replace("T", " ")
                sender = (m.group(2) or m.group(3) or "").strip() or None
                body = m.group(4)
                rec_type, p_status = _classify_message_body(body) if sender else _classify_system_body(body)
                mid = _next_id()
                records.append(
                    {
                        "doc_id": mid,
                        "message_id": mid,
                        "timestamp": ts_raw,
                        "sender": sender,
                        "text": body,
                        "record_type": rec_type,
                        "source_file": source_file,
                        "source_line_start": line_no,
                        "source_line_end": line_no,
                        "parsing_status": p_status,
                        "is_multiline": False,
                    }
                )
            elif clean_ln.strip():
                if records and records[-1]["record_type"] == "message":
                    records[-1]["text"] += "\n" + clean_ln
                    records[-1]["source_line_end"] = line_no
                    records[-1]["is_multiline"] = True
                    if records[-1]["parsing_status"] == "ok":
                        records[-1]["parsing_status"] = "multiline"
                else:
                    if len(warnings) < 25:
                        warnings.append(f"Line {line_no}: unparsed record preserved")
                    mid = _next_id()
                    records.append(
                        {
                            "doc_id": mid,
                            "message_id": mid,
                            "timestamp": None,
                            "sender": None,
                            "text": clean_ln,
                            "record_type": "unparsed",
                            "source_file": source_file,
                            "source_line_start": line_no,
                            "source_line_end": line_no,
                            "parsing_status": "unparsed",
                            "is_multiline": False,
                        }
                    )

    columns = [
        "doc_id",
        "message_id",
        "timestamp",
        "sender",
        "text",
        "record_type",
        "source_file",
        "source_line_start",
        "source_line_end",
        "parsing_status",
        "is_multiline",
    ]
    df = pd.DataFrame(records, columns=columns) if records else pd.DataFrame(columns=columns)

    type_counts = Counter(df["record_type"].tolist()) if not df.empty else Counter()
    multiline_count = int(df["is_multiline"].sum()) if not df.empty else 0
    participants = (
        [str(p) for p in df["sender"].dropna().astype(str).value_counts().index.tolist()[:200]]
        if not df.empty and "sender" in df.columns
        else []
    )

    return ParseResult(
        df=df,
        profile=active_profile,
        detected_profile=detected_profile,
        encoding=used_encoding,
        date_order=used_order,
        timestamp_format_label=ts_label,
        total_lines=len(raw_lines),
        total_records=len(df),
        message_count=int(type_counts.get("message", 0)),
        call_count=int(type_counts.get("call", 0)),
        system_count=int(type_counts.get("system", 0)),
        deleted_count=int(type_counts.get("deleted", 0)),
        media_count=int(type_counts.get("media", 0)),
        multiline_count=multiline_count,
        unparsed_count=int(type_counts.get("unparsed", 0)),
        invalid_timestamp_count=invalid_ts,
        participants=participants,
        warnings=warnings,
        raw_preview=raw_preview,
    )


def write_jsonl_records(df: pd.DataFrame, out_path) -> None:
    """Persist normalized internal records as UTF-8 JSONL alongside raw sources."""
    with open(out_path, "w", encoding="utf-8") as fh:
        for rec in df.to_dict(orient="records"):
            clean = {k: (None if isinstance(v, float) and pd.isna(v) else v) for k, v in rec.items()}
            fh.write(json.dumps(clean, ensure_ascii=False) + "\n")
