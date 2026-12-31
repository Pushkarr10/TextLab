# TextLab — Guided Local NLP Research Laboratory

**TextLab** is a local-first, open-source NLP experimentation laboratory built with **Streamlit**, a **persistent IPython kernel engine (`jupyter_client` + ZeroMQ)**, **SQLite (WAL mode)**, and an optional low-latency **Starlette ASGI + WebSocket API**.

## Six-Stage Research Workflow

TextLab guides you sequentially through real data preparation, exploration, and experimentation — never hiding algorithms behind black-box buttons or mutating original datasets:

1. **Dataset Import** — Secure ZIP inspection (blocks traversal, symlinks, encrypted entries, and ZIP bombs), multi-format parsing (`TXT`, `CSV`, `TSV`, `JSON`, `JSONL`), smart auto-detection and mapping of `text`, `doc_id`, `sender`, and `timestamp` fields, and untouched raw archive preservation.
2. **Dataset Filtering** — Backend-driven participant, temporal (date range, year, month, hour-of-day), keyword (include any/all, exclude, exact phrase, regex), length, emoji/URL/number, empty, and duplicate filtering. Saves immutable `filtered` dataset versions with full lineage.
3. **Exploration & Intelligence** — Live statistics calculated from the active dataset version: overview & composition, temporal trends & inactive gaps, raw vs stopword-filtered vocabulary, configurable n-grams, Unicode grapheme-cluster emoji analytics, custom expression tracking (variants kept distinct unless explicitly grouped), strictly statistical conversational metrics, and custom search/inspection.
4. **Text Preprocessing** — 12 toggleable, reproducible cleaning operations with before/after diff preview, vocabulary deltas, and immutable `processed` dataset versioning.
5. **NLP Experimentation** — Categorized templates across Text Representation, Linguistic Processing, Classification, Clustering, Topic Modelling, Sentiment Analysis, and Similarity & Retrieval — each opens as fully editable Python code targeting the active dataset.
6. **Advanced Python Lab** — Multi-tab editor backed by an isolated persistent IPython kernel per project over local ZeroMQ. Variables persist across runs, relative paths point to the project root, and DataFrames, Matplotlib PNGs, and interactive Plotly figures render inline.

## Quick Start

```powershell
git clone https://github.com/Pushkarr10/TextLab.git
cd TextLab
pip install -r requirements.txt

# Launch Streamlit Workbench (zero-hop in-process engine)
.\scripts\run_streamlit.ps1
# or:
streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501

# Optional Starlette ASGI REST + WebSocket API
.\scripts\run_api.ps1
```

## Testing

```powershell
python -m pytest -v
```

## Security Notice

User-written Python runs locally with your OS user account's permissions. Keep servers bound to `127.0.0.1` and only run code from trusted projects.
