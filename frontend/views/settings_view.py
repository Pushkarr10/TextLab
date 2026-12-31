"""Settings & local runtime diagnostics view."""
from __future__ import annotations

import importlib.metadata
import platform
import sys

import pandas as pd
import streamlit as st

from backend.app.services.runtime import TextLabRuntime
from frontend.components import render_stage_header


def render_settings_view(rt: TextLabRuntime) -> None:
    render_stage_header(
        "Preferences",
        "Settings & Environment",
        "Local-first workspace preferences, runtime diagnostics, and trust boundaries.",
    )

    c1, c2 = st.columns(2)
    with c1:
        dark = st.toggle("Dark theme", value=bool(st.session_state.get("dark_theme", True)))
        if dark != st.session_state["dark_theme"]:
            st.session_state["dark_theme"] = dark
            st.rerun()
        timeout = st.number_input(
            "Kernel execution timeout (seconds)",
            min_value=5.0,
            max_value=600.0,
            value=float(st.session_state.get("kernel_timeout", 60.0)),
            step=5.0,
        )
        st.session_state["kernel_timeout"] = float(timeout)

    with c2:
        st.caption(f"**Python:** `{platform.python_version()}` (`{sys.executable}`)")
        st.caption(f"**Active kernels:** `{rt.kernels.active_count()}`")
        st.caption(f"**Workspace:** `{rt.settings.workspace_dir}`")
        st.caption("**API architecture:** Zero-hop in-process Streamlit runtime + local ZeroMQ kernels + optional Starlette ASGI API (`127.0.0.1:8000`).")

    st.warning(
        "User-written Python runs locally with your OS user permissions. Keep servers bound to `127.0.0.1` and run code only from trusted projects."
    )

    with st.expander("Installed NLP & runtime packages"):
        pkgs = [
            "streamlit", "starlette", "uvicorn", "pydantic", "pandas", "numpy",
            "scipy", "scikit-learn", "nltk", "regex", "plotly", "matplotlib",
            "ipython", "ipykernel", "jupyter_client", "pyzmq", "sentence-transformers",
        ]
        rows = []
        for p in pkgs:
            try:
                ver = importlib.metadata.version(p)
            except importlib.metadata.PackageNotFoundError:
                ver = "not installed"
            rows.append({"Package": p, "Version": ver})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
