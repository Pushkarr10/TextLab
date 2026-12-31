# TextLab — Local NLP Experimentation Workbench

**TextLab** is a local-first, open-source NLP experimentation workbench built with **Streamlit**, a **persistent IPython kernel engine (`jupyter_client` + ZeroMQ)**, **SQLite**, and an optional low-latency **Starlette ASGI + WebSocket API**.

No cloud services, no paid APIs, and no black-box automated NLP buttons — you write, run, modify, and compare real Python NLP algorithms with full control.

## Why This Stack? (Lowest-Lag Architecture)

- **Zero-hop Streamlit → Engine path:** Streamlit caches a singleton `TextLabRuntime` via `@st.cache_resource`, calling backend services directly in-process (**~0 ms HTTP/serialization overhead**).
- **Direct ZeroMQ Kernel Execution:** Each project gets its own isolated, persistent IPython kernel process (`jupyter_client` over local ZMQ sockets). Variables survive across runs and separate projects never share namespaces.
- **Starlette ASGI + WebSocket API:** For headless scripts or future React/Monaco frontends, `backend/app/main.py` exposes the exact same services via Starlette ASGI (`127.0.0.1:8000`) with lower dispatch overhead than heavier wrappers and native WebSocket IOPub streaming.

## Prerequisites

- Python 3.10+ (tested on Python 3.14)
- Packages listed in `backend/requirements.txt`

## Installation

```powershell
git clone https://github.com/Pushkarr10/TextLab.git
cd TextLab
pip install -r backend/requirements.txt
```

## Running Locally

### Start the Streamlit Workbench (Recommended)
```powershell
.\scripts\run_streamlit.ps1
# or directly:
streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```
Open `http://127.0.0.1:8501` in your browser.

### Start the Optional Starlette ASGI API
```powershell
.\scripts\run_api.ps1
# or directly:
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

## Quick Workflow

1. Create a project in the left sidebar (provisions `workspace/projects/<slug>/`).
2. Open **Ingestion**, upload a `.zip` containing `.txt`, `.csv`, `.tsv`, `.json`, or `.jsonl` files, inspect entries, select files, extract safely, map the text column/field, and register the dataset.
3. Open **Explorer** to inspect real stats, interactive Plotly charts, search/filter documents, and save filtered subsets as new immutable datasets.
4. Open **Code Lab**, load a dataset using a **relative path**:
   ```python
   import pandas as pd
   df = pd.read_csv("data/processed/<dataset>.csv")
   df.head()
   ```
5. Execute custom Python, view DataFrames, inline Matplotlib PNGs, and interactive Plotly figures, inspect live kernel variables, and save scripts independently of kernel state.
6. Record runs under **Experiments** (captures SHA-256 dataset/script hashes and environment versions) and compare results side by side.

## Running Tests

```powershell
python -m pytest -v
```

Tests verify ZIP traversal/bomb guards, format parsing, duplicate detection, filtering, persistent kernel variables, error tracebacks, DataFrame & Matplotlib outputs, project isolation, restart persistence, and Starlette API endpoints.

## Security Notice

User-written Python code runs locally with your OS user account's permissions. Keep both servers bound strictly to `127.0.0.1` and only run code from trusted projects.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/DATA_INGESTION.md](docs/DATA_INGESTION.md)
- [docs/EXECUTION_ENGINE.md](docs/EXECUTION_ENGINE.md)
- [docs/API_REFERENCE.md](docs/API_REFERENCE.md)
- [docs/WORKSPACE_STRUCTURE.md](docs/WORKSPACE_STRUCTURE.md)
- [docs/DEVELOPMENT_GUIDE.md](docs/DEVELOPMENT_GUIDE.md)
