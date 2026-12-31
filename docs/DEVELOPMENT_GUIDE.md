# Development Guide

## Running Locally

```powershell
# UI (zero-hop in-process runtime)
streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501

# Optional Starlette ASGI API
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

## Testing

```powershell
python -m pytest -v
```

## Adding New Starter Templates

Add an entry to `TEMPLATES` in `backend/app/services/templates.py`. Templates are plain editable Python scripts and never execute automatically.

## Environment Overrides

- `TEXTLAB_WORKSPACE_DIR` — override the default `./workspace` directory location.
