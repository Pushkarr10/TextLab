"""Pydantic v2 request/response models shared by services, Streamlit UI, and ASGI API."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DatasetStage = Literal["raw", "filtered", "processed"]


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field(default="", max_length=500)


class ProjectOut(BaseModel):
    id: str
    name: str
    slug: str
    description: str
    created_at: str
    updated_at: str


class ArchiveEntry(BaseModel):
    member_path: str
    filename: str
    extension: str
    format: str
    compressed_size: int
    uncompressed_size: int
    compression_ratio: float
    supported: bool
    warning: str = ""


class ArchiveInspection(BaseModel):
    archive_name: str
    total_entries: int
    supported_entries: int
    total_compressed_bytes: int
    total_uncompressed_bytes: int
    entries: list[ArchiveEntry]
    rejected_entries: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class DatasetStats(BaseModel):
    total_documents: int = 0
    empty_documents: int = 0
    duplicate_documents: int = 0
    duplicate_rate: float = 0.0
    missing_values: int = 0
    avg_char_count: float = 0.0
    avg_word_count: float = 0.0
    min_char_count: int = 0
    max_char_count: int = 0
    min_word_count: int = 0
    max_word_count: int = 0
    unique_vocab_estimate: int = 0
    top_words: list[dict[str, Any]] = Field(default_factory=list)


class DatasetMetadataSummary(BaseModel):
    columns: list[str] = Field(default_factory=list)
    has_sender: bool = False
    participants: list[str] = Field(default_factory=list)
    participant_count: int = 0
    has_timestamp: bool = False
    valid_timestamps: int = 0
    invalid_timestamps: int = 0
    date_min: str | None = None
    date_max: str | None = None
    record_type_counts: dict[str, int] = Field(default_factory=dict)
    parser_profile: str = ""
    timestamp_format: str = ""
    multiline_count: int = 0
    unparsed_count: int = 0


class DatasetOut(BaseModel):
    id: str
    project_id: str
    name: str
    original_filename: str
    source_format: str
    stage: DatasetStage = "raw"
    version: int = 1
    relative_path: str
    raw_relative_path: str = ""
    text_field: str
    doc_id_field: str | None = None
    sender_field: str | None = None
    timestamp_field: str | None = None
    num_documents: int
    stats: DatasetStats
    metadata_summary: DatasetMetadataSummary = Field(default_factory=DatasetMetadataSummary)
    sha256: str = ""
    parent_dataset_id: str | None = None
    filter_meta: dict[str, Any] = Field(default_factory=dict)
    processing_meta: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class DatasetFilterRequest(BaseModel):
    # Legacy / general search
    search: str = ""
    use_regex: bool = False
    case_sensitive: bool = False

    # Participant filtering
    selected_participants: list[str] = Field(default_factory=list)
    excluded_participants: list[str] = Field(default_factory=list)

    # Temporal filtering (ISO date strings YYYY-MM-DD, ints for month/year/hour)
    start_date: str | None = None
    end_date: str | None = None
    selected_months: list[int] = Field(default_factory=list)
    selected_years: list[int] = Field(default_factory=list)
    hour_start: int | None = Field(default=None, ge=0, le=23)
    hour_end: int | None = Field(default=None, ge=0, le=23)
    drop_invalid_timestamps: bool = False

    # Content filtering
    include_keywords: list[str] = Field(default_factory=list)
    include_mode: Literal["any", "all"] = "any"
    exclude_keywords: list[str] = Field(default_factory=list)
    exact_phrase: str = ""
    expressions: list[str] = Field(default_factory=list)

    # Structural filters
    selected_record_types: list[str] = Field(default_factory=list)
    excluded_record_types: list[str] = Field(default_factory=list)
    multiline_only: bool = False
    min_words: int | None = None
    max_words: int | None = None
    min_chars: int | None = None
    max_chars: int | None = None
    exclude_empty: bool = False
    exclude_duplicates: bool = False
    require_emoji: bool | None = None       # True = only with emoji, False = without
    require_url: bool | None = None
    require_number: bool | None = None
    exclude_indices: list[int] = Field(default_factory=list)


class FilterSummary(BaseModel):
    total_before: int = 0
    remaining: int = 0
    excluded: int = 0
    retention_pct: float = 0.0
    active_filters: list[str] = Field(default_factory=list)


class SaveSubsetRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    filter: DatasetFilterRequest


class PreprocessingConfig(BaseModel):
    lowercase: bool = False
    normalize_whitespace: bool = True
    remove_html: bool = False
    url_mode: Literal["keep", "remove", "replace"] = "keep"
    url_replacement: str = "<URL>"
    special_chars_mode: Literal["keep", "remove"] = "keep"
    number_mode: Literal["keep", "remove", "replace"] = "keep"
    number_replacement: str = "<NUM>"
    remove_punctuation: bool = False
    emoji_mode: Literal["keep", "remove", "replace"] = "keep"
    emoji_replacement: str = "<EMOJI>"
    remove_stopwords: bool = False
    custom_stopwords: list[str] = Field(default_factory=list)
    tokenize: bool = False
    tokenizer: Literal["regex", "whitespace"] = "regex"
    stemming: bool = False
    lemmatization: bool = False
    drop_empty_after: bool = False


class ExecuteRequest(BaseModel):
    code: str = Field(..., min_length=1)
    timeout: float = Field(default=60.0, gt=0.5, le=600.0)


class OutputItem(BaseModel):
    kind: Literal["stdout", "stderr", "text", "dataframe", "image_png", "plotly", "html", "error"]
    data: Any
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExecutionResult(BaseModel):
    project_id: str
    status: Literal["ok", "error", "timeout", "interrupted"]
    execution_count: int
    duration_ms: float
    stdout: str = ""
    stderr: str = ""
    error_name: str = ""
    error_value: str = ""
    traceback: list[str] = Field(default_factory=list)
    outputs: list[OutputItem] = Field(default_factory=list)


class KernelStatus(BaseModel):
    project_id: str
    alive: bool
    state: str
    pid: int | None = None
    execution_count: int = 0
    python_executable: str = ""
    cwd: str = ""


class ExperimentCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    dataset_id: str | None = None
    script_path: str = ""
    status: Literal["draft", "completed", "failed", "archived"] = "completed"
    duration_ms: float = 0.0
    stdout: str = ""
    stderr: str = ""
    error_text: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list)


class ExperimentOut(BaseModel):
    id: str
    project_id: str
    name: str
    description: str
    dataset_id: str | None = None
    script_path: str
    status: str
    duration_ms: float
    stdout: str
    stderr: str
    error_text: str
    metrics: dict[str, Any]
    artifacts: list[str]
    env: dict[str, Any]
    dataset_sha256: str
    script_sha256: str
    executed_at: str | None = None
    created_at: str


class FileEntry(BaseModel):
    name: str
    relative_path: str
    is_dir: bool
    size_bytes: int
    extension: str
    modified_at: str
