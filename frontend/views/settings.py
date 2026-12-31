"""Settings, Theme, API Latency Architecture & Environment Diagnostics view."""
from __future__ import annotations

import importlib.metadata
import platform
import sys

import pandas as pd
import streamlit as st

from backend.app.services.runtime import TextLabRuntime


def render_settings(rt: TextLabRuntime, project_id: str | None) -> None:
    st.markdown(
        """
        <div class="tl-header">
            <div>
                <h3 style="margin:0;">Settings & Environment</h3>
                <span class="tl-muted">Local-first runtime configuration, latency architecture, and diagnostics</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Interface & Execution")
        dark = st.toggle("Dark IDE theme", value=bool(st.session_state.get("dark_theme", True)))
        if dark != st.session_state["dark_theme"]:
            st.session_state["dark_theme"] = dark
            st.rerun()

        timeout = st.number_input(
            "Default kernel execution timeout (seconds)",
            min_value=5.0,
            max_value=600.0,
            value=float(st.session_state.get("kernel_timeout", 60.0)),
            step=5.0,
        )
        st.session_state["kernel_timeout"] = float(timeout)

    with c2:
        st.markdown("#### Low-Latency API Architecture")
        st.success(
            "**Active UI Path:** Zero-hop in-process Python service calls (`@st.cache_resource`) "
            "+ persistent local **ZeroMQ** IPython kernel per project — eliminating HTTP loopback lag."
        )
        st.info(
            "**Optional External API:** Starlette ASGI + WebSocket server (`backend/app/main.py`) "
            "bound to `127.0.0.1:8000` for headless scripting or future React/Monaco clients."
        )

    st.warning(
        "**Local Trust Boundary:** User-written Python code executes directly inside your local Python "
        "environment with full OS user permissions. Only run code from trusted projects, and never expose "
        "the backend or Streamlit server to a public network."
    )

    st.markdown("#### Runtime Diagnostics")
    d1, d2, d3 = st.columns(3)
    d1.metric("Python", platform.python_version())
    d2.metric("Active Kernels", rt.kernels.active_count())
    d3.metric("SQLite Path", rt.settings.db_path.name)

    st.caption(f"Executable: `{sys.executable}`")
    st.caption(f"Workspace root: `{rt.settings.workspace_dir}`")

    pkgs = [
        "streamlit", "starlette", "uvicorn", "pydantic", "pandas", "numpy",
        "scipy", "scikit-learn", "nltk", "matplotlib", "matplotlib-inline",
        "plotly", "ipython", "ipykernel", "jupyter_client", "pyzmq", "pyarrow",
    ]
    rows = []
    for p in pkgs:
        try:
            ver = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            ver = "not installed"
        rows.append({"Package": p, "Version": ver})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
