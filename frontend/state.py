"""Zero-hop runtime caching and session state initialization for Streamlit."""
from __future__ import annotations

import streamlit as st

from backend.app.services.runtime import TextLabRuntime


@st.cache_resource(show_spinner=False)
def get_runtime() -> TextLabRuntime:
    """Singleton backend runtime held in memory for 0 ms IPC overhead."""
    return TextLabRuntime()


def init_session_state() -> None:
    defaults = {
        "dark_theme": True,
        "active_project_id": None,
        "active_dataset_id": None,
        "active_page": "Code Lab",
        "kernel_timeout": 60.0,
        "editor_tabs": {},          # project_id -> dict[tab_name, {"path": str, "code": str, "dirty": bool}]
        "active_tab": {},           # project_id -> tab_name
        "last_execution": {},       # project_id -> ExecutionResult dict
        "execution_history": {},    # project_id -> list[ExecutionResult dict]
        "pending_ingestion": None,  # dict holding raw zip bytes + inspection result
        "extracted_batch": None,    # dict holding extracted files & schemas
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def get_project_tabs(project_id: str) -> dict[str, dict]:
    tabs_by_proj = st.session_state["editor_tabs"]
    if project_id not in tabs_by_proj or not tabs_by_proj[project_id]:
        tabs_by_proj[project_id] = {
            "scratch.py": {
                "path": "scripts/scratch.py",
                "code": (
                    "# TextLab Persistent IPython Scratchpad\n"
                    "# Working directory is automatically set to this project root.\n"
                    "import os\n"
                    "import pandas as pd\n\n"
                    "print('Project CWD:', os.getcwd())\n"
                    "print('Processed datasets:', os.listdir('data/processed'))\n"
                ),
                "dirty": False,
            }
        }
        st.session_state["active_tab"][project_id] = "scratch.py"
    return tabs_by_proj[project_id]
