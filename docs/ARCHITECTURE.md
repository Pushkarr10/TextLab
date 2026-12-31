# Architecture

TextLab uses a modular, local-first monolith with two front doors sharing a single Python service core (`TextLabRuntime`):

```text
Streamlit Workbench (streamlit_app.py)      Starlette ASGI API (backend/app/main.py)
      │ zero-hop @st.cache_resource               │ REST + WebSocket (/ws/kernel/{id})
      └──────────────────────┬────────────────────┘
                             ▼
                  TextLabRuntime (backend/app/services/runtime.py)
     ┌──────────────┬────────┴────────┬───────────────┬──────────────┐
ProjectService  IngestionService  DatasetService  KernelPool  ExperimentService
     │              │                 │               │              │
     └──────────────┴────────┬────────┴───────────────┴──────────────┘
                             ▼
          SQLite (WAL mode) + Local Project Workspaces (workspace/projects/<slug>/)
```

## Latency Decision

- **UI path:** Calling `TextLabRuntime` directly inside Streamlit eliminates localhost HTTP serialization and TCP overhead (~0 ms dispatch).
- **Execution path:** Persistent `jupyter_client` kernels speak over local **ZeroMQ** sockets rather than spawning a Python subprocess per click.
- **External API path:** `starlette 1.3.1` + `uvicorn` + `websockets` + `pydantic v2` provides low-overhead ASGI routing and streaming WebSocket execution with zero extra dependencies.
