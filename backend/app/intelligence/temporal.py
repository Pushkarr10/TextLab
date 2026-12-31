"""Temporal statistics: day/week/month/year/hour, weekday vs weekend, peaks, gaps, rolling avg."""
from __future__ import annotations

from typing import Any, Literal

import pandas as pd

from backend.app.datasets.filtering import parse_timestamp_series

FreqMode = Literal["day", "week", "month", "year"]
_PERIOD_MAP = {"day": "D", "week": "W", "month": "M", "year": "Y"}


def analyze_temporal(
    df: pd.DataFrame,
    timestamp_col: str | None = "timestamp",
    sender_col: str | None = "sender",
    grouping: FreqMode = "day",
    rolling_window: int = 7,
) -> dict[str, Any]:
    if df.empty or not timestamp_col or timestamp_col not in df.columns:
        return {"available": False, "reason": "No timestamp column mapped for this dataset."}

    ts = parse_timestamp_series(df[timestamp_col])
    valid_mask = ts.notna()
    invalid_count = int((~valid_mask).sum())
    if not valid_mask.any():
        return {
            "available": False,
            "reason": f"All {invalid_count} timestamp values could not be parsed.",
            "invalid_timestamps": invalid_count,
        }

    work = pd.DataFrame({"ts": ts[valid_mask]})
    has_sender = bool(sender_col and sender_col in df.columns)
    if has_sender:
        work["sender"] = df.loc[valid_mask, sender_col].fillna("(Unknown)").astype(str)

    freq = _PERIOD_MAP.get(grouping, "D")
    work["period"] = work["ts"].dt.to_period(freq).dt.start_time

    # Series by chosen grouping + rolling average
    series_df = work.groupby("period", as_index=False).size().rename(columns={"size": "count"}).sort_values("period")
    win = max(1, min(rolling_window, max(1, len(series_df))))
    series_df["rolling_avg"] = series_df["count"].rolling(window=win, min_periods=1).mean().round(2)
    series_df["period_str"] = series_df["period"].dt.strftime("%Y-%m-%d" if grouping in ("day", "week") else ("%Y-%m" if grouping == "month" else "%Y"))

    # Participant comparison over selected grouping
    participant_series: list[dict[str, Any]] = []
    if has_sender:
        top_p = work["sender"].value_counts().head(8).index.tolist()
        p_grp = (
            work[work["sender"].isin(top_p)]
            .groupby(["period", "sender"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
            .sort_values("period")
        )
        p_grp["period_str"] = p_grp["period"].dt.strftime("%Y-%m-%d" if grouping in ("day", "week") else ("%Y-%m" if grouping == "month" else "%Y"))
        participant_series = p_grp[["period_str", "sender", "count"]].to_dict(orient="records")

    # Hourly (0-23)
    hour_counts = work["ts"].dt.hour.value_counts().reindex(range(24), fill_value=0).sort_index()
    by_hour = [{"hour": int(h), "count": int(c)} for h, c in hour_counts.items()]
    peak_hour = int(hour_counts.idxmax())

    # Weekday vs Weekend
    is_weekend = work["ts"].dt.dayofweek >= 5
    weekday_count = int((~is_weekend).sum())
    weekend_count = int(is_weekend.sum())

    # Monthly calendar distribution (Jan..Dec)
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    m_counts = work["ts"].dt.month.value_counts().reindex(range(1, 13), fill_value=0).sort_index()
    by_month_cal = [{"month": month_names[m - 1], "month_num": m, "count": int(c)} for m, c in m_counts.items()]

    # Day / Month / Year summary counts
    daily_grp = work["ts"].dt.floor("D").value_counts().sort_index()
    peak_day_row = daily_grp.idxmax()
    peak_day = {"date": peak_day_row.strftime("%Y-%m-%d"), "count": int(daily_grp.max())}

    # Longest inactive gaps (consecutive sorted timestamps)
    sorted_ts = work["ts"].sort_values().reset_index(drop=True)
    gaps: list[dict[str, Any]] = []
    if len(sorted_ts) >= 2:
        diffs = sorted_ts.diff()
        top_gap_idx = diffs.dropna().sort_values(ascending=False).head(5).index
        for idx in top_gap_idx:
            delta = diffs.loc[idx]
            hours = round(delta.total_seconds() / 3600.0, 2)
            days = round(delta.total_seconds() / 86400.0, 2)
            gaps.append(
                {
                    "start": sorted_ts.loc[idx - 1].isoformat(sep=" ", timespec="seconds"),
                    "end": sorted_ts.loc[idx].isoformat(sep=" ", timespec="seconds"),
                    "gap_hours": hours,
                    "gap_days": days,
                }
            )

    return {
        "available": True,
        "valid_timestamps": int(valid_mask.sum()),
        "invalid_timestamps": invalid_count,
        "date_min": sorted_ts.iloc[0].isoformat(sep=" ", timespec="seconds"),
        "date_max": sorted_ts.iloc[-1].isoformat(sep=" ", timespec="seconds"),
        "grouping": grouping,
        "rolling_window": win,
        "series": series_df[["period_str", "count", "rolling_avg"]].to_dict(orient="records"),
        "participant_series": participant_series,
        "by_hour": by_hour,
        "by_month_calendar": by_month_cal,
        "weekday_vs_weekend": {"weekday": weekday_count, "weekend": weekend_count},
        "peak_day": peak_day,
        "peak_hour": peak_hour,
        "longest_gaps": gaps,
        "by_year": [
            {"year": int(y), "count": int(c)}
            for y, c in work["ts"].dt.year.value_counts().sort_index().items()
        ],
    }
