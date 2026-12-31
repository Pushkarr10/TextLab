# Data Ingestion Pipeline

Pipeline steps:

1. **ZIP Upload** — bounded compressed size check (`max_zip_upload_bytes = 100 MB`).
2. **Archive Inspection** — reads `ZipInfo` headers without extracting; flags unsupported formats and rejects unsafe entries.
3. **Security Validation** (`backend/app/ingestion/zip_guard.py`):
   - Blocks `..` path traversal, absolute paths (`/foo`), Windows drive prefixes (`C:\`), null bytes, and symlinks.
   - Blocks encrypted entries and OS metadata (`__MACOSX/`, `._*`).
   - Enforces max entry count (`2,000`), max single-file size (`100 MB`), max total uncompressed size (`300 MB`), and ZIP-bomb compression ratio threshold (`> 100x` when > 1 MB).
   - Runs CRC integrity check (`testzip()`).
4. **User File Selection** — only explicitly selected supported files are extracted.
5. **Untouched Raw Preservation** — original ZIP is stored under `data/raw/<batch>/` without overwriting existing batches.
6. **Schema Detection & Parsing** (`backend/app/ingestion/parsers.py`):
   - `TXT`: whole-file or line-by-line document mode.
   - `CSV` / `TSV`: column preview, selectable text column & optional doc ID column.
   - `JSON` / `JSONL`: flattened dot-path field selector for nested objects; malformed JSONL lines are reported rather than silently swallowed.
7. **Dataset Registration** — writes clean UTF-8 CSV under `data/processed/`, computes real statistics and SHA-256 hash, and stores metadata in SQLite.
