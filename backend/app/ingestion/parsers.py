"""Format-aware text dataset parsers (TXT, CSV, TSV, JSON, JSONL)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from charset_normalizer import from_bytes


def decode_text_bytes(raw: bytes) -> str:
    if not raw:
        return ""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        result = from_bytes(raw).best()
        if result is not None:
            return str(result)
        return raw.decode("latin-1", errors="replace")


def read_text_file(path: Path) -> str:
    return decode_text_bytes(path.read_bytes())


def _flatten_keys(obj: Any, prefix: str = "", max_depth: int = 3) -> list[str]:
    keys: list[str] = []
    if max_depth <= 0 or not isinstance(obj, dict):
        return keys
    for k, v in obj.items():
        full = f"{prefix}.{k}" if prefix else str(k)
        keys.append(full)
        if isinstance(v, dict):
            keys.extend(_flatten_keys(v, prefix=full, max_depth=max_depth - 1))
    return keys


def _get_nested(obj: Any, dot_path: str) -> Any:
    current = obj
    for part in dot_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    if isinstance(current, (dict, list)):
        return json.dumps(current, ensure_ascii=False)
    return current


def detect_schema(file_path: Path, fmt: str) -> dict[str, Any]:
    """Inspect a file and return available columns/fields plus sample preview rows."""
    if fmt == "txt":
        content = read_text_file(file_path)
        lines = [ln for ln in content.splitlines() if ln.strip()]
        return {
            "format": "txt",
            "fields": ["text"],
            "supports_line_mode": True,
            "preview_count": len(lines),
            "sample": [{"text": content[:300]}],
            "errors": [],
        }

    if fmt in ("csv", "tsv"):
        sep = "\t" if fmt == "tsv" else ","
        try:
            df = pd.read_csv(file_path, sep=sep, nrows=5, encoding_errors="replace")
            return {
                "format": fmt,
                "fields": [str(c) for c in df.columns],
                "supports_line_mode": False,
                "preview_count": len(df),
                "sample": df.fillna("").astype(str).to_dict(orient="records"),
                "errors": [],
            }
        except Exception as exc:
            return {
                "format": fmt,
                "fields": [],
                "supports_line_mode": False,
                "preview_count": 0,
                "sample": [],
                "errors": [str(exc)],
            }

    if fmt in ("json", "jsonl"):
        records: list[dict[str, Any]] = []
        errors: list[str] = []
        raw_text = read_text_file(file_path)
        if fmt == "jsonl":
            for lineno, line in enumerate(raw_text.splitlines(), start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        records.append(item)
                    else:
                        records.append({"text": str(item)})
                except json.JSONDecodeError as exc:
                    errors.append(f"Line {lineno}: {exc}")
                if len(records) >= 5:
                    break
        else:
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, list):
                    for item in parsed[:5]:
                        records.append(item if isinstance(item, dict) else {"text": str(item)})
                elif isinstance(parsed, dict):
                    # Check if dict wraps a single list of records
                    list_values = [k for k, v in parsed.items() if isinstance(v, list)]
                    if len(list_values) == 1 and parsed[list_values[0]]:
                        inner = parsed[list_values[0]][:5]
                        for item in inner:
                            records.append(item if isinstance(item, dict) else {"text": str(item)})
                    else:
                        records.append(parsed)
                else:
                    records.append({"text": str(parsed)})
            except json.JSONDecodeError as exc:
                errors.append(str(exc))

        field_set: list[str] = []
        seen: set[str] = set()
        for rec in records:
            for key in _flatten_keys(rec):
                if key not in seen:
                    seen.add(key)
                    field_set.append(key)

        sample = [
            {k: ("" if _get_nested(r, k) is None else str(_get_nested(r, k))[:200]) for k in field_set}
            for r in records[:5]
        ]
        return {
            "format": fmt,
            "fields": field_set,
            "supports_line_mode": False,
            "preview_count": len(records),
            "sample": sample,
            "errors": errors,
        }

    return {
        "format": fmt,
        "fields": [],
        "supports_line_mode": False,
        "preview_count": 0,
        "sample": [],
        "errors": [f"Unsupported format: {fmt}"],
    }


def parse_files_to_dataframe(
    file_paths: list[tuple[Path, str]],
    text_field: str = "text",
    doc_id_field: str | None = None,
    txt_line_mode: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Parse one or more extracted files into a unified DataFrame with a `text` column."""
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    auto_idx = 0

    for path, fmt in file_paths:
        source_name = path.name
        try:
            if fmt == "txt":
                content = read_text_file(path)
                if txt_line_mode:
                    for line_no, line in enumerate(content.splitlines(), start=1):
                        auto_idx += 1
                        rows.append(
                            {
                                "doc_id": f"{path.stem}_{line_no}",
                                "text": line,
                                "source_file": source_name,
                            }
                        )
                else:
                    auto_idx += 1
                    rows.append(
                        {
                            "doc_id": path.stem,
                            "text": content,
                            "source_file": source_name,
                        }
                    )

            elif fmt in ("csv", "tsv"):
                sep = "\t" if fmt == "tsv" else ","
                df = pd.read_csv(path, sep=sep, encoding_errors="replace")
                if text_field not in df.columns:
                    raise ValueError(
                        f"Selected text column '{text_field}' not found in {source_name}. "
                        f"Available: {list(df.columns)}"
                    )
                if doc_id_field and doc_id_field not in df.columns:
                    raise ValueError(
                        f"Selected ID column '{doc_id_field}' not found in {source_name}."
                    )
                for idx, rec in df.iterrows():
                    auto_idx += 1
                    doc_id = (
                        str(rec[doc_id_field])
                        if doc_id_field and pd.notna(rec[doc_id_field])
                        else f"{path.stem}_{idx}"
                    )
                    text_val = "" if pd.isna(rec[text_field]) else str(rec[text_field])
                    row_data: dict[str, Any] = {
                        "doc_id": doc_id,
                        "text": text_val,
                        "source_file": source_name,
                    }
                    # Preserve additional metadata columns
                    for col in df.columns:
                        if col not in (text_field, doc_id_field):
                            val = rec[col]
                            row_data[str(col)] = None if pd.isna(val) else val
                    rows.append(row_data)

            elif fmt in ("json", "jsonl"):
                raw_text = read_text_file(path)
                items: list[Any] = []
                if fmt == "jsonl":
                    for lineno, line in enumerate(raw_text.splitlines(), start=1):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            items.append(json.loads(line))
                        except json.JSONDecodeError as exc:
                            errors.append(f"{source_name} line {lineno}: {exc}")
                else:
                    parsed = json.loads(raw_text)
                    if isinstance(parsed, list):
                        items = parsed
                    elif isinstance(parsed, dict):
                        list_keys = [k for k, v in parsed.items() if isinstance(v, list)]
                        if len(list_keys) == 1:
                            items = parsed[list_keys[0]]
                        else:
                            items = [parsed]
                    else:
                        items = [{"text": str(parsed)}]

                for idx, item in enumerate(items):
                    auto_idx += 1
                    if isinstance(item, dict):
                        val = _get_nested(item, text_field)
                        text_val = "" if val is None else str(val)
                        doc_val = _get_nested(item, doc_id_field) if doc_id_field else None
                        doc_id = str(doc_val) if doc_val is not None else f"{path.stem}_{idx}"
                        row_data = {
                            "doc_id": doc_id,
                            "text": text_val,
                            "source_file": source_name,
                        }
                        for k, v in item.items():
                            if k not in (text_field, doc_id_field) and not isinstance(v, (dict, list)):
                                row_data[str(k)] = v
                    else:
                        row_data = {
                            "doc_id": f"{path.stem}_{idx}",
                            "text": str(item),
                            "source_file": source_name,
                        }
                    rows.append(row_data)
            else:
                errors.append(f"Unsupported format '{fmt}' for {source_name}")
        except Exception as exc:
            errors.append(f"{source_name}: {exc}")

    if not rows:
        return pd.DataFrame(columns=["doc_id", "text", "source_file"]), errors
    return pd.DataFrame(rows), errors
