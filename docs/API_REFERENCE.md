# API Reference (Starlette ASGI)

Base URL: `http://127.0.0.1:8000` (bound strictly to localhost).

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Runtime health & active kernel count |
| `GET` | `/api/templates` | List starter templates (pass `?name=<file>` for content) |
| `GET` | `/api/projects` | List projects |
| `POST` | `/api/projects` | Create project & provision directories |
| `GET` | `/api/projects/{project_id}` | Get project details |
| `DELETE` | `/api/projects/{project_id}` | Shutdown kernel & delete project |
| `GET` | `/api/projects/{project_id}/datasets` | List registered datasets |
| `POST` | `/api/projects/{project_id}/datasets/inspect-zip` | Multipart ZIP inspection |
| `POST` | `/api/projects/{project_id}/datasets/extract` | Extract selected entries & register dataset |
| `GET` | `/api/datasets/{dataset_id}/stats` | Dataset statistics |
| `GET` | `/api/datasets/{dataset_id}/preview` | Paginated preview (`limit`, `offset`) |
| `POST` | `/api/datasets/{dataset_id}/filter` | Non-destructive search/filter preview |
| `POST` | `/api/datasets/{dataset_id}/subset` | Save filtered subset as new dataset |
| `GET` | `/api/projects/{project_id}/kernel/status` | Kernel state, PID & execution count |
| `POST` | `/api/projects/{project_id}/kernel/start` | Start persistent kernel |
| `POST` | `/api/projects/{project_id}/kernel/restart` | Restart kernel (clear state) |
| `POST` | `/api/projects/{project_id}/kernel/interrupt` | Interrupt running execution |
| `POST` | `/api/projects/{project_id}/kernel/execute` | Execute Python code synchronously |
| `GET` | `/api/projects/{project_id}/kernel/variables` | Inspect user namespace variables |
| `WS` | `/ws/kernel/{project_id}` | Stream IOPub execution output live |
| `GET` | `/api/projects/{project_id}/experiments` | List experiments |
| `POST` | `/api/projects/{project_id}/experiments` | Record experiment with hashes & env snapshot |
| `GET` | `/api/projects/{project_id}/files?path=.` | Safe directory listing inside project root |
