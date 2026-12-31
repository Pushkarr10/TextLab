"""Helpers for normalizing Jupyter IOPub MIME bundles into TextLab OutputItems."""
from __future__ import annotations

import json
import re
from typing import Any

from backend.app.models.schemas import OutputItem

ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def strip_ansi(text: str) -> str:
    return ANSI_ESCAPE_RE.sub("", text or "")


def truncate_text(text: str, limit: int = 200_000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit:,} characters]"


def parse_display_bundle(data: dict[str, Any], metadata: dict[str, Any] | None = None) -> list[OutputItem]:
    """Convert a Jupyter `display_data` or `execute_result` MIME dict into OutputItems."""
    meta = metadata or {}
    items: list[OutputItem] = []

    if "application/vnd.textlab.dataframe+json" in data:
        raw_df = data["application/vnd.textlab.dataframe+json"]
        try:
            payload = json.loads(raw_df) if isinstance(raw_df, str) else raw_df
            if isinstance(payload, dict) and "records" in payload:
                items.append(OutputItem(kind="dataframe", data=payload, metadata=meta))
                return items
        except (json.JSONDecodeError, TypeError):
            pass

    if "application/vnd.plotly.v1+json" in data:
        raw_plot = data["application/vnd.plotly.v1+json"]
        try:
            payload = json.loads(raw_plot) if isinstance(raw_plot, str) else raw_plot
            if isinstance(payload, dict) and ("data" in payload or "layout" in payload):
                items.append(OutputItem(kind="plotly", data=payload, metadata=meta))
                return items
        except (json.JSONDecodeError, TypeError):
            pass

    if "image/png" in data:
        img = data["image/png"]
        if isinstance(img, bytes):
            import base64
            img = base64.b64encode(img).decode("ascii")
        items.append(OutputItem(kind="image_png", data=img, metadata=meta))
        return items

    if "text/html" in data and data["text/html"]:
        html = str(data["text/html"])
        items.append(OutputItem(kind="html", data=html, metadata=meta))
        return items

    if "text/plain" in data and data["text/plain"] is not None:
        items.append(OutputItem(kind="text", data=truncate_text(str(data["text/plain"])), metadata=meta))

    return items
