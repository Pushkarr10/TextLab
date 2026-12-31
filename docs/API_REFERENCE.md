# API Reference (Starlette ASGI)

Base URL: `http://127.0.0.1:8000` (bound strictly to localhost).

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Runtime health & active kernel count |
| `GET` | `/api/catalog` | Categorized NLP experimentation catalog |
| `GET` | `/api/templates` | Starter script templates (`?name=<file>`) |
| `GET/POST` | `/api/projects` | List or create projects |
| `GET/DELETE` | `/api/projects/{id}` | Inspect or delete project |
| `GET` | `/api/projects/{id}/datasets` | List versioned datasets |
| `POST` | `/api/projects/{id}/datasets/inspect-zip` | Safe multipart ZIP inspection |
| `POST` | `/api/projects/{id}/datasets/extract` | Extract selected files & map `text`, `doc_id`, `sender`, `timestamp` |
| `GET` | `/api/datasets/{id}/stats` | Dataset summary statistics |
| `GET` | `/api/datasets/{id}/lineage` | Full `[raw -> filtered -> processed]` lineage chain |
| `GET` | `/api/datasets/{id}/preview` | Paginated record preview |
| `GET` | `/api/datasets/{id}/intelligence?section=...` | `overview`, `temporal`, `vocabulary`, `ngrams`, `emojis`, `expressions`, `conversational` |
| `POST` | `/api/datasets/{id}/filter` | Non-destructive backend filtering + summary counts |
| `POST` | `/api/datasets/{id}/subset` | Save immutable `filtered` dataset version |
| `POST` | `/api/datasets/{id}/preprocess` | Preview or save (`save_as`) immutable `processed` dataset version |
| `GET/POST` | `/api/projects/{id}/kernel/{status,start,restart,interrupt,execute,variables}` | Persistent kernel lifecycle |
| `WS` | `/ws/kernel/{id}` | Live IOPub execution streaming |
| `GET/POST` | `/api/projects/{id}/experiments` | List or record experiments |
| `GET` | `/api/projects/{id}/files?path=.` | Path-confined file listing |
