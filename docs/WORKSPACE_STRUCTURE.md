# Workspace Structure

Every project created in TextLab receives an isolated directory under `workspace/projects/<slug>/`:

```text
<slug>/
  data/
    raw/         # Untouched uploaded ZIP archives & extracted raw copies
    processed/   # Parsed UTF-8 CSV datasets ready for Python
    filtered/    # Immutable subsets created from Dataset Explorer
  notebooks/     # Optional notebooks
  scripts/       # Editable Python scripts (saved independently of kernel state)
  outputs/
    plots/       # Saved figure outputs
    reports/     # Saved analysis reports
  experiments/   # JSON experiment snapshots with dataset/script SHA-256 hashes
  metadata/      # Project metadata
  README.md      # Auto-generated workspace guide
```

All metadata (projects, datasets, experiments, execution logs) is persisted locally in `workspace/textlab.db` (SQLite with WAL mode).
