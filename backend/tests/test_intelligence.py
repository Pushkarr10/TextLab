"""Statistical correctness tests for Dataset Intelligence modules."""
from __future__ import annotations

import pandas as pd

from backend.app.intelligence.conversational import analyze_conversational
from backend.app.intelligence.emojis import analyze_emojis, extract_emojis
from backend.app.intelligence.expressions import track_expressions
from backend.app.intelligence.ngrams import analyze_ngrams
from backend.app.intelligence.overview import compute_overview
from backend.app.intelligence.temporal import analyze_temporal
from backend.app.intelligence.vocabulary import analyze_vocabulary


def _chat_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sender": ["A", "A", "B", "A", "B"],
            "timestamp": [
                "2025-01-01 10:00:00",
                "2025-01-01 10:02:00",
                "2025-01-01 10:07:00",
                "2025-01-04 12:00:00",
                "2025-01-04 12:10:00",
            ],
            "text": [
                "hmm how are you? 😊",
                "hmmm check this out 👨‍👩‍👧‍👦",
                "okay yeah lol 👍👍",
                "the quick brown fox",
                "the quick brown fox",
            ],
        }
    )


def test_overview_and_empty_dataset():
    empty_ov = compute_overview(pd.DataFrame(columns=["text"]))
    assert empty_ov["total_documents"] == 0

    df = _chat_fixture()
    ov = compute_overview(df)
    assert ov["total_documents"] == 5
    assert ov["duplicate_documents"] == 1
    assert ov["unique_participants"] == 2
    assert ov["has_timestamp"] is True
    assert ov["median_words_per_doc"] > 0


def test_temporal_analysis_and_malformed_timestamps():
    df = _chat_fixture()
    temp = analyze_temporal(df, grouping="day", rolling_window=2)
    assert temp["available"] is True
    assert len(temp["series"]) == 2
    assert temp["longest_gaps"][0]["gap_days"] > 2.0

    bad = pd.DataFrame({"timestamp": ["nope", "invalid"], "text": ["a", "b"]})
    bad_res = analyze_temporal(bad)
    assert bad_res["available"] is False


def test_vocabulary_raw_vs_stopwords_and_ngrams():
    df = _chat_fixture()
    voc = analyze_vocabulary(df, top_n=10, min_word_len=1)
    assert voc["total_tokens_raw"] > voc["total_tokens_filtered"]
    assert voc["unique_words_raw"] >= voc["unique_words_filtered"]

    ng = analyze_ngrams(df, n=2)
    assert any(r["ngram"] == "the quick" and r["count"] == 2 for r in ng["top"])


def test_unicode_emoji_graphemes_and_expression_tracking():
    # Verify ZWJ family cluster counts as 1 emoji grapheme, not broken codepoints
    ems = extract_emojis("hi 👨‍👩‍👧‍👦 and 👍🏻 and 🇮🇳")
    assert len(ems) == 3

    df = _chat_fixture()
    em_stats = analyze_emojis(df)
    assert em_stats["total_occurrences"] == 4
    assert em_stats["messages_with_emoji"] == 3
    assert em_stats["multi_emoji_messages"] == 1

    # Distinct variants by default
    sep = track_expressions(df, ["hmm", "hmmm", "okay"])
    by_label = {r["expression"]: r["total_occurrences"] for r in sep["summary"]}
    assert by_label["hmm"] == 1
    assert by_label["hmmm"] == 1
    assert by_label["okay"] == 1

    # Explicit grouping only when supplied
    grp = track_expressions(df, ["hmm", "hmmm"], group_variants={"hmmm": "hmm"})
    assert grp["summary"][0]["expression"] == "hmm"
    assert grp["summary"][0]["total_occurrences"] == 2


def test_conversational_metrics():
    df = _chat_fixture()
    conv = analyze_conversational(df, response_max_minutes=60.0)
    assert conv["available"] is True
    assert conv["total_questions"] == 1
    assert conv["alternations"] == 3
    # Response times counted: B replied in 5 min (10:02->10:07), B replied in 10 min (12:00->12:10)
    resp_b = next(r for r in conv["response_times"] if r["participant"] == "B")
    assert resp_b["replies_counted"] == 2
    assert resp_b["median_minutes"] == 7.5
