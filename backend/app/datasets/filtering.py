"""Complete backend-driven dataset filtering (participant, temporal, content, structural)."""
from __future__ import annotations

import re

import pandas as pd

from backend.app.intelligence.emojis import has_emoji
from backend.app.models.schemas import DatasetFilterRequest, FilterSummary

URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
NUMBER_RE = re.compile(r"\d+")


def parse_timestamp_series(series: pd.Series) -> pd.Series:
    """Safely parse heterogeneous timestamp strings without inventing missing dates."""
    if series.empty:
        return pd.Series(dtype="datetime64[ns]", index=series.index)
    # Try numeric epoch timestamps if purely numeric
    non_null = series.dropna()
    if len(non_null) > 0:
        num = pd.to_numeric(non_null, errors="coerce")
        if num.notna().all():
            median_abs = float(num.abs().median())
            unit = "ms" if median_abs > 1e11 else "s"
            return pd.to_datetime(pd.to_numeric(series, errors="coerce"), unit=unit, errors="coerce")
    return pd.to_datetime(series, errors="coerce", format="mixed")


def apply_filters(
    df: pd.DataFrame,
    flt: DatasetFilterRequest,
    text_col: str = "text",
    sender_col: str | None = "sender",
    timestamp_col: str | None = "timestamp",
) -> tuple[pd.DataFrame, FilterSummary]:
    """Apply all configured filters non-destructively and return (filtered_df, summary)."""
    total_before = len(df)
    if df.empty or text_col not in df.columns:
        return df.copy(), FilterSummary(total_before=total_before, remaining=total_before, excluded=0, retention_pct=100.0 if total_before else 0.0)

    out = df.copy()
    texts = out[text_col].fillna("").astype(str)
    mask = pd.Series(True, index=out.index)
    active: list[str] = []

    # 1. Participant filtering
    if sender_col and sender_col in out.columns:
        senders = out[sender_col].fillna("(Unknown)").astype(str)
        if flt.selected_participants:
            mask &= senders.isin(set(flt.selected_participants))
            active.append(f"Participants: {len(flt.selected_participants)} selected")
        if flt.excluded_participants:
            mask &= ~senders.isin(set(flt.excluded_participants))
            active.append(f"Excluded participants: {', '.join(flt.excluded_participants[:4])}")

    # 2. Temporal filtering
    has_temporal_filter = any(
        [
            flt.start_date,
            flt.end_date,
            flt.selected_months,
            flt.selected_years,
            flt.hour_start is not None,
            flt.hour_end is not None,
            flt.drop_invalid_timestamps,
        ]
    )
    if has_temporal_filter and timestamp_col and timestamp_col in out.columns:
        ts = parse_timestamp_series(out[timestamp_col])
        valid = ts.notna()
        if flt.drop_invalid_timestamps:
            mask &= valid
            active.append("Drop invalid timestamps")
        if flt.start_date:
            start_dt = pd.to_datetime(flt.start_date, errors="coerce")
            if pd.notna(start_dt):
                mask &= valid & (ts >= start_dt)
                active.append(f"From {flt.start_date}")
        if flt.end_date:
            end_dt = pd.to_datetime(flt.end_date, errors="coerce")
            if pd.notna(end_dt):
                # Inclusive end-of-day
                end_inclusive = end_dt + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
                mask &= valid & (ts <= end_inclusive)
                active.append(f"Until {flt.end_date}")
        if flt.selected_years:
            mask &= valid & ts.dt.year.isin(set(flt.selected_years))
            active.append(f"Years: {sorted(flt.selected_years)}")
        if flt.selected_months:
            mask &= valid & ts.dt.month.isin(set(flt.selected_months))
            active.append(f"Months: {sorted(flt.selected_months)}")
        if flt.hour_start is not None or flt.hour_end is not None:
            h_start = 0 if flt.hour_start is None else int(flt.hour_start)
            h_end = 23 if flt.hour_end is None else int(flt.hour_end)
            if h_start <= h_end:
                mask &= valid & ts.dt.hour.between(h_start, h_end)
            else:
                # Overnight wrap (e.g. 22:00 -> 04:00)
                mask &= valid & ((ts.dt.hour >= h_start) | (ts.dt.hour <= h_end))
            active.append(f"Hours: {h_start:02d}:00–{h_end:02d}:59")

    # 3. Structural & record-type filtering
    if "record_type" in out.columns:
        rtypes = out["record_type"].fillna("message").astype(str)
        if flt.selected_record_types:
            mask &= rtypes.isin(set(flt.selected_record_types))
            active.append(f"Record types: {', '.join(flt.selected_record_types)}")
        if flt.excluded_record_types:
            mask &= ~rtypes.isin(set(flt.excluded_record_types))
            active.append(f"Excluded types: {', '.join(flt.excluded_record_types)}")

    if flt.multiline_only and "is_multiline" in out.columns:
        mask &= out["is_multiline"].astype(bool)
        active.append("Multiline only")

    if flt.exclude_empty:
        mask &= texts.str.strip() != ""
        active.append("Drop empty")

    if flt.exclude_duplicates:
        mask &= ~texts.str.strip().duplicated(keep="first")
        active.append("Drop duplicates")

    char_lens = texts.str.len()
    word_lens = texts.str.split().str.len()

    if flt.min_chars is not None and flt.min_chars > 0:
        mask &= char_lens >= flt.min_chars
        active.append(f"Min chars ≥ {flt.min_chars}")
    if flt.max_chars is not None:
        mask &= char_lens <= flt.max_chars
        active.append(f"Max chars ≤ {flt.max_chars}")
    if flt.min_words is not None and flt.min_words > 0:
        mask &= word_lens >= flt.min_words
        active.append(f"Min words ≥ {flt.min_words}")
    if flt.max_words is not None:
        mask &= word_lens <= flt.max_words
        active.append(f"Max words ≤ {flt.max_words}")

    # 4. Content filtering
    if flt.include_keywords:
        kws = [k.strip() for k in flt.include_keywords if k.strip()]
        if kws:
            if flt.include_mode == "all":
                for kw in kws:
                    mask &= texts.str.contains(kw, case=flt.case_sensitive, regex=False, na=False)
            else:
                kw_mask = pd.Series(False, index=out.index)
                for kw in kws:
                    kw_mask |= texts.str.contains(kw, case=flt.case_sensitive, regex=False, na=False)
                mask &= kw_mask
            active.append(f"Include ({flt.include_mode}): {', '.join(kws[:4])}")

    if flt.exclude_keywords:
        kws = [k.strip() for k in flt.exclude_keywords if k.strip()]
        for kw in kws:
            mask &= ~texts.str.contains(kw, case=flt.case_sensitive, regex=False, na=False)
        if kws:
            active.append(f"Exclude: {', '.join(kws[:4])}")

    if flt.exact_phrase.strip():
        phrase = flt.exact_phrase.strip()
        mask &= texts.str.contains(phrase, case=flt.case_sensitive, regex=False, na=False)
        active.append(f'Phrase: "{phrase}"')

    if flt.expressions:
        exps = [e.strip() for e in flt.expressions if e.strip()]
        if exps:
            flags = 0 if flt.case_sensitive else re.IGNORECASE
            pat = "|".join(rf"\b{re.escape(e)}\b" for e in exps)
            mask &= texts.str.contains(pat, regex=True, flags=flags, na=False)
            active.append(f"Expressions: {', '.join(exps[:4])}")

    if flt.search:
        if flt.use_regex:
            try:
                mask &= texts.str.contains(
                    flt.search, case=flt.case_sensitive, regex=True, na=False
                )
            except re.error as exc:
                raise ValueError(f"Invalid regular expression: {exc}") from exc
            active.append(f"Regex: {flt.search}")
        else:
            mask &= texts.str.contains(
                flt.search, case=flt.case_sensitive, regex=False, na=False
            )
            active.append(f'Search: "{flt.search}"')

    if flt.require_url is True:
        mask &= texts.str.contains(URL_RE, na=False)
        active.append("Contains URL")
    elif flt.require_url is False:
        mask &= ~texts.str.contains(URL_RE, na=False)
        active.append("No URL")

    if flt.require_number is True:
        mask &= texts.str.contains(NUMBER_RE, na=False)
        active.append("Contains number")
    elif flt.require_number is False:
        mask &= ~texts.str.contains(NUMBER_RE, na=False)
        active.append("No number")

    if flt.require_emoji is not None:
        # Compute only on rows still passing previous masks for speed
        idx_candidates = out.index[mask]
        em_hits = texts.loc[idx_candidates].map(has_emoji)
        if flt.require_emoji:
            mask.loc[idx_candidates] = em_hits
            active.append("Contains emoji")
        else:
            mask.loc[idx_candidates] = ~em_hits
            active.append("No emoji")

    if flt.exclude_indices:
        drop_set = set(flt.exclude_indices)
        mask &= ~out.index.isin(drop_set)
        active.append(f"Excluded {len(drop_set)} manual row(s)")

    filtered_df = out.loc[mask].copy()
    remaining = len(filtered_df)
    excluded = total_before - remaining
    retention = round((remaining / total_before) * 100.0, 2) if total_before else 0.0
    return filtered_df, FilterSummary(
        total_before=total_before,
        remaining=remaining,
        excluded=excluded,
        retention_pct=retention,
        active_filters=active,
    )
