"""Configurable, reproducible text preprocessing pipeline (12 toggleable operations)."""
from __future__ import annotations

import html
import re
import string
from collections import Counter
from typing import Any

import pandas as pd

from backend.app.intelligence.emojis import extract_emojis
from backend.app.intelligence.vocabulary import get_stopwords
from backend.app.models.schemas import PreprocessingConfig

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9'_<>]+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _get_stemmer():
    try:
        from nltk.stem import PorterStemmer
        return PorterStemmer()
    except Exception:
        return None


def _get_lemmatizer():
    try:
        from nltk.stem import WordNetLemmatizer
        lem = WordNetLemmatizer()
        # Probe WordNet corpus availability once (fails cleanly offline if not downloaded)
        lem.lemmatize("testing")
        return lem
    except Exception:
        return None


def _clean_text(
    text: str,
    cfg: PreprocessingConfig,
    stopwords: set[str],
    stemmer: Any,
    lemmatizer: Any,
    notes: set[str],
) -> tuple[str, list[str] | None]:
    out = str(text) if text is not None else ""

    if cfg.remove_html:
        out = html.unescape(_HTML_TAG_RE.sub(" ", out))

    if cfg.url_mode == "remove":
        out = _URL_RE.sub(" ", out)
    elif cfg.url_mode == "replace":
        out = _URL_RE.sub(f" {cfg.url_replacement} ", out)

    if cfg.emoji_mode != "keep":
        found = extract_emojis(out)
        if found:
            for em in set(found):
                repl = " " if cfg.emoji_mode == "remove" else f" {cfg.emoji_replacement} "
                out = out.replace(em, repl)

    if cfg.number_mode == "remove":
        out = _NUMBER_RE.sub(" ", out)
    elif cfg.number_mode == "replace":
        out = _NUMBER_RE.sub(f" {cfg.number_replacement} ", out)

    if cfg.lowercase:
        out = out.lower()

    if cfg.remove_punctuation:
        out = out.translate(_PUNCT_TABLE)

    if cfg.special_chars_mode == "remove":
        # Preserve emojis if emoji_mode == keep, letters, digits, whitespace, and replacement placeholders
        if cfg.emoji_mode == "keep":
            kept_emojis = set(extract_emojis(out))
            if kept_emojis:
                out = "".join(ch if (ch.isalnum() or ch.isspace() or ch in "<>_" or ch in kept_emojis) else " " for ch in out)
            else:
                out = re.sub(r"[^A-Za-z0-9\s<>_]+", " ", out)
        else:
            out = re.sub(r"[^A-Za-z0-9\s<>_]+", " ", out)

    if cfg.normalize_whitespace:
        out = _WS_RE.sub(" ", out).strip()

    needs_tokens = cfg.remove_stopwords or cfg.tokenize or cfg.stemming or cfg.lemmatization
    tokens: list[str] | None = None
    if needs_tokens:
        tokens = out.split() if cfg.tokenizer == "whitespace" else _TOKEN_RE.findall(out)

        if cfg.remove_stopwords:
            tokens = [t for t in tokens if t.lower() not in stopwords]

        if cfg.stemming:
            if stemmer is not None:
                tokens = [stemmer.stem(t) for t in tokens]
            else:
                notes.add("PorterStemmer unavailable; stemming skipped.")

        if cfg.lemmatization:
            if lemmatizer is not None:
                tokens = [lemmatizer.lemmatize(t) for t in tokens]
            else:
                notes.add(
                    "NLTK WordNet corpus is not downloaded locally; lemmatization skipped "
                    "(run `nltk.download('wordnet')` locally to enable)."
                )

        out = " ".join(tokens)

    if cfg.normalize_whitespace:
        out = _WS_RE.sub(" ", out).strip()

    return out, tokens


def _vocab_size(texts: list[str]) -> int:
    vocab: Counter[str] = Counter()
    for t in texts[:40_000]:
        if t:
            vocab.update(tok.lower() for tok in _TOKEN_RE.findall(t))
    return len(vocab)


def run_preprocessing(
    df: pd.DataFrame,
    cfg: PreprocessingConfig,
    text_col: str = "text",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run pipeline non-destructively, returning (processed_df, report)."""
    if df.empty or text_col not in df.columns:
        return df.copy(), {
            "original_count": len(df),
            "processed_count": len(df),
            "removed_count": 0,
            "changed_count": 0,
            "vocab_before": 0,
            "vocab_after": 0,
            "vocab_delta": 0,
            "config": cfg.model_dump(),
            "notes": [],
            "preview_diffs": [],
        }

    orig_texts = df[text_col].fillna("").astype(str).tolist()
    stopwords = get_stopwords(cfg.custom_stopwords) if cfg.remove_stopwords else set()
    stemmer = _get_stemmer() if cfg.stemming else None
    lemmatizer = _get_lemmatizer() if cfg.lemmatization else None
    notes: set[str] = set()

    processed_texts: list[str] = []
    tokens_col: list[str] = []
    changed_count = 0

    for orig in orig_texts:
        new_txt, toks = _clean_text(orig, cfg, stopwords, stemmer, lemmatizer, notes)
        processed_texts.append(new_txt)
        if toks is not None and cfg.tokenize:
            tokens_col.append(" | ".join(toks))
        if new_txt != orig:
            changed_count += 1

    out_df = df.copy()
    out_df["original_text"] = orig_texts
    out_df[text_col] = processed_texts
    if cfg.tokenize:
        out_df["tokens"] = tokens_col

    removed_count = 0
    if cfg.drop_empty_after:
        keep_mask = out_df[text_col].str.strip() != ""
        removed_count = int((~keep_mask).sum())
        out_df = out_df.loc[keep_mask].copy()

    vb = _vocab_size(orig_texts)
    va = _vocab_size(out_df[text_col].tolist())

    preview_diffs = [
        {"index": int(df.index[i]), "original": orig_texts[i], "processed": processed_texts[i], "changed": orig_texts[i] != processed_texts[i]}
        for i in range(min(30, len(orig_texts)))
    ]

    return out_df, {
        "original_count": len(df),
        "processed_count": len(out_df),
        "removed_count": removed_count,
        "changed_count": changed_count,
        "vocab_before": vb,
        "vocab_after": va,
        "vocab_delta": va - vb,
        "config": cfg.model_dump(),
        "notes": sorted(notes),
        "preview_diffs": preview_diffs,
    }
