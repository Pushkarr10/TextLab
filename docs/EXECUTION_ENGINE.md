# Persistent Execution Engine

Implemented in `backend/app/execution/kernel_manager.py` and `outputs.py`.

## Design

- **One persistent IPython kernel per project** (`ProjectKernelSession`) managed by `KernelPool`.
- Uses the active Python interpreter (`sys.executable -m ipykernel_launcher`) so installed NLP libraries (`pandas`, `numpy`, `scikit-learn`, `nltk`, `matplotlib`, `plotly`) match the host environment.
- Working directory (`cwd`) is forced to `workspace/projects/<slug>/` on start so relative paths like `pd.read_csv("data/processed/sample.csv")` work immediately.
- Strict isolation: separate subprocess, ZeroMQ connection ports, working directory, and global namespace per project.

## Rich Output Capture

Kernel bootstrap configures:
- **Matplotlib inline PNGs** via `matplotlib_inline.backend_inline` (`plt.show()` emits `image/png`).
- **Plotly interactive JSON** via a custom `application/vnd.plotly.v1+json` renderer (`fig.show()` and bare trailing `fig`).
- **Pandas DataFrames** via `application/vnd.textlab.dataframe+json` bounded preview payloads (`200 rows × 50 cols`) alongside full shape metadata.
- **Streams & Errors**: captures `stdout`, `stderr`, `ename`, `evalue`, and ANSI-stripped tracebacks without killing the kernel.
- **Controls**: configurable timeout, interrupt signal, restart (clears namespace), and clean `atexit` shutdown.

## Local Trust Boundary

User code runs inside the local Python environment with OS user privileges. Do not expose TextLab to untrusted networks.
