# Architecture

TextLab uses a modular local-first monolith sharing a single in-process runtime (`TextLabRuntime`):

```text
Streamlit Research UI (6 Stages)             Starlette ASGI API (backend/app/main.py)
   │ zero-hop @st.cache_resource                  │ REST + WebSocket (/ws/kernel/{id})
   └──────────────────────┬───────────────────────┘
                          ▼
               TextLabRuntime (backend/app/services/runtime.py)
  ┌───────────┬───────────┼───────────┬──────────────┬──────────────┐
Projects  Ingestion   Filtering  Intelligence  Preprocessing  KernelPool / Experiments
  │           │           │           │              │              │
  └───────────┴───────────┴───────────┴──────────────┴──────────────┘
                          ▼
      SQLite v2 (WAL mode, lineage) + Local Workspaces (workspace/projects/<slug>/)
```

## Dataset Lineage Model

Every dataset row carries `stage` (`raw` | `filtered` | `processed`), `version`, `parent_dataset_id`, `sender_field`, `timestamp_field`, `filter_meta_json`, `processing_meta_json`, and `metadata_summary_json`. Original imported archives and datasets are never silently modified.

## Low-Latency Execution

- **UI → Backend:** Zero-hop Python calls (`@st.cache_resource`) plus `@st.cache_data` keyed on `(dataset_id, sha256, config)`.
- **Code Execution:** Isolated persistent IPython subprocess per project over local ZeroMQ sockets.
- **External API:** Lightweight `starlette` ASGI + WebSocket server bound to `127.0.0.1:8000`.
