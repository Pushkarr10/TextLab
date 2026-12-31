"""Tests for raw conversational TXT parsing, encodings, re-parsing, record filtering, and hmm tracker."""
from __future__ import annotations

import json
from pathlib import Path

from backend.app.datasets.filtering import apply_filters
from backend.app.ingestion.txt_parser import parse_raw_text
from backend.app.intelligence.hmm_tracker import analyze_hmm_length_over_time
from backend.app.models.schemas import DatasetFilterRequest, ProjectCreate


SAMPLE_BRACKET_CHAT = (
    "Messages and calls are end-to-end encrypted. No one outside of this chat can read them.\n"
    "[9/11/26, 8:47:28 AM] - [Call]\n"
    "[9/11/26, 8:49:10 AM] Alice: Meet at 10:30: okay? 😊\n"
    "second line of message\n"
    "third line with unicode — café\n"
    "[9/12/26, 9:00:00 PM] Bob: hmm sounds good\n"
    "[9/15/26, 9:05:12 PM] Alice: hmmmm let me check\n"
    "[9/15/26, 9:06:00 PM] Bob: <Media omitted>\n"
    "[9/16/26, 1:15:00 PM] Alice: This message was deleted\n"
    "[9/25/26, 10:00:00 AM] Bob: hm okay 👍\n"
)


def test_whatsapp_bracket_parser_all_edge_cases():
    res = parse_raw_text(SAMPLE_BRACKET_CHAT.encode("utf-8-sig"), source_file="chat.txt", profile="auto")
    assert res.detected_profile == "whatsapp_bracket"
    assert res.encoding == "utf-8-sig"
    assert res.date_order == "mdy"  # 9/25 proves month-first
    assert res.message_count == 4
    assert res.call_count == 1
    assert res.system_count == 1
    assert res.media_count == 1
    assert res.deleted_count == 1
    assert res.multiline_count == 1
    assert res.unparsed_count == 0
    assert res.invalid_timestamp_count == 0
    assert set(res.participants) == {"Alice", "Bob"}

    # Colons inside message body & multiline continuation preserved with exact line range
    alice_first = res.df[(res.df["sender"] == "Alice") & (res.df["record_type"] == "message")].iloc[0]
    assert "Meet at 10:30: okay? 😊" in alice_first["text"]
    assert "second line of message" in alice_first["text"]
    assert "café" in alice_first["text"]
    assert alice_first["source_line_start"] == 3
    assert alice_first["source_line_end"] == 5
    assert bool(alice_first["is_multiline"]) is True

    # Filter record types: messages only
    msgs_only, summary = apply_filters(res.df, DatasetFilterRequest(selected_record_types=["message"]))
    assert len(msgs_only) == 4
    assert summary.excluded == 4

    # Multiline only
    ml_only, _ = apply_filters(res.df, DatasetFilterRequest(multiline_only=True))
    assert len(ml_only) == 1


def test_whatsapp_dash_and_malformed_lines_preserved():
    raw = (
        "random header without timestamp\n"
        "25/09/2026, 14:30 - Alice: hello world\n"
        "25/09/2026, 14:31 - Bob: hmmm reply\n"
    ).encode("utf-8")
    res = parse_raw_text(raw, source_file="android.txt", profile="auto")
    assert res.detected_profile == "whatsapp_dash"
    assert res.date_order == "dmy"
    assert res.unparsed_count == 1  # header preserved, never silently dropped
    assert res.message_count == 2


def test_raw_txt_registration_preserves_original_and_jsonl(runtime):
    proj = runtime.projects.create_project(ProjectCreate(name="raw_txt_proj"))
    raw_bytes = SAMPLE_BRACKET_CHAT.encode("utf-8")
    ds, parsed = runtime.ingestion.register_raw_text_dataset(
        proj.id, "my_chat", raw_bytes, "chat.txt", profile="auto"
    )
    assert ds.source_format == "txt_parsed"
    assert ds.num_documents == parsed.total_records
    assert ds.metadata_summary.has_sender is True
    assert ds.metadata_summary.has_timestamp is True
    assert ds.metadata_summary.record_type_counts["message"] == 4
    assert ds.metadata_summary.record_type_counts["call"] == 1

    # Original TXT untouched & JSONL persisted
    root = runtime.projects.project_root(proj.id)
    assert (root / ds.raw_relative_path).read_bytes() == raw_bytes
    jsonl_rel = ds.processing_meta["jsonl_path"]
    jsonl_lines = (root / jsonl_rel).read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines) == parsed.total_records
    assert json.loads(jsonl_lines[0])["record_type"] == "system"

    # Re-parse with line_based profile creates separate version without overwriting original
    ds_lines, p_lines = runtime.ingestion.register_raw_text_dataset(
        proj.id, "my_chat_lines", raw_bytes, "chat.txt", profile="line_based"
    )
    assert ds_lines.id != ds.id
    assert p_lines.profile == "line_based"
    assert (root / ds.raw_relative_path).read_bytes() == raw_bytes


def test_hmm_m_count_against_time():
    res = parse_raw_text(SAMPLE_BRACKET_CHAT.encode("utf-8"), source_file="chat.txt")
    hmm = analyze_hmm_length_over_time(res.df[res.df["record_type"] == "message"], grouping="day")
    assert hmm["total_occurrences"] == 3  # hmm(2), hmmmm(4), hm(1)
    assert hmm["max_m_count"] == 4
    assert round(hmm["avg_m_count"], 2) == round((2 + 4 + 1) / 3, 2)
    assert len(hmm["timeline"]) == 3
    assert len(hmm["scatter"]) == 3
    assert {r["m_count"]: r["occurrences"] for r in hmm["distribution"]} == {1: 1, 2: 1, 4: 1}


def test_latin1_encoding_fallback():
    raw = "Café naïve résumé\nLine two".encode("latin-1")
    res = parse_raw_text(raw, source_file="legacy.txt", profile="line_based", encoding="latin-1")
    assert res.total_records == 2
    assert "Café" in res.df.iloc[0]["text"]
