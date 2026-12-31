"""Stage 6 — Focused Advanced Python Laboratory (persistent IPython kernel over ZeroMQ)."""
from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.app.models.schemas import ExecutionResult, ExperimentCreate, OutputItem
from backend.app.services.runtime import TextLabRuntime
from frontend.components import get_active_dataset, render_dataset_context, render_stage_header
from frontend.state import get_project_tabs


def _render_output_item(item: OutputItem, key_prefix: str, idx: int) -> None:
    if item.kind == "stdout":
        st.code(str(item.data), language="text")
    elif item.kind == "stderr":
        st.warning(str(item.data))
    elif item.kind == "text":
        st.code(str(item.data), language="python")
    elif item.kind == "dataframe":
        payload = item.data
        records = payload.get("records", [])
        shape = payload.get("shape", [len(records), len(payload.get("columns", []))])
        st.caption(
            f"DataFrame · {shape[0]:,} rows × {shape[1]:,} cols"
            + (" (preview truncated)" if payload.get("truncated_rows") or payload.get("truncated_cols") else "")
        )
        st.dataframe(pd.DataFrame(records), use_container_width=True, height=300)
    elif item.kind == "image_png":
        raw = base64.b64decode(item.data) if isinstance(item.data, str) else item.data
        st.image(BytesIO(raw), use_container_width=False)
    elif item.kind == "plotly":
        st.plotly_chart(go.Figure(item.data), use_container_width=True, key=f"{key_prefix}_plotly_{idx}")
    elif item.kind == "html":
        st.components.v1.html(str(item.data), height=320, scrolling=True)
    elif item.kind == "error":
        data = item.data
        tb = "\n".join(data.get("traceback", []))
        st.error(f"**{data.get('ename', 'Error')}**: {data.get('evalue', '')}")
        if tb:
            st.code(tb, language="text")


def render_lab_stage(rt: TextLabRuntime, project_id: str) -> None:
    render_stage_header(
        "Stage 6 of 6",
        "Advanced Python Laboratory",
        "Write and execute custom Python with a persistent IPython kernel per project. "
        "Variables remain in memory across runs and relative paths resolve to this project root.",
    )

    active_ds = get_active_dataset(rt, project_id)
    if active_ds is not None:
        render_dataset_context(rt, active_ds)

    tabs_map = get_project_tabs(project_id, default_dataset_path=active_ds.relative_path if active_ds else None)
    tab_names = list(tabs_map.keys())
    active_name = st.session_state["active_tab"].get(project_id, tab_names[0])
    if active_name not in tabs_map:
        active_name = tab_names[0]
        st.session_state["active_tab"][project_id] = active_name

    kstatus = rt.kernels.status(project_id)

    # Minimal tab & file bar
    tb1, tb2, tb3, tb4, tb5 = st.columns([2.2, 1.4, 0.85, 0.9, 0.9])
    chosen = tb1.selectbox("Active script", tab_names, index=tab_names.index(active_name), label_visibility="collapsed", key=f"lab_tab_{project_id}")
    if chosen != active_name:
        st.session_state["active_tab"][project_id] = chosen
        active_name = chosen

    new_name = tb2.text_input("New file", placeholder="new_script.py", label_visibility="collapsed", key=f"lab_new_{project_id}")
    if tb3.button("New", use_container_width=True):
        fn = new_name.strip() or f"script_{len(tabs_map) + 1}.py"
        if not fn.endswith(".py"):
            fn += ".py"
        tabs_map[fn] = {"path": f"scripts/{fn}", "code": "# Custom NLP experiment\n", "dirty": True}
        st.session_state["active_tab"][project_id] = fn
        st.rerun()

    if tb4.button("Open", use_container_width=True):
        st.session_state[f"lab_show_open_{project_id}"] = not st.session_state.get(f"lab_show_open_{project_id}", False)

    if tb5.button("Close", use_container_width=True, disabled=len(tab_names) <= 1):
        tabs_map.pop(active_name, None)
        st.session_state["active_tab"][project_id] = next(iter(tabs_map))
        st.rerun()

    # Quick laboratory snippet: count number of 'm' in 'hmm' against time
    if active_ds is not None:
        with st.expander("Laboratory tool: `m` in `hmm` vs Time"):
            st.caption("Tracks the length of repeated `m`s in `hm`/`hmm`/`hmmm`/... across timestamps in your active dataset.")
            if st.button("Open `hmm` m-count vs Time Script in Editor"):
                hmm_code = f'''"""Count the number of 'm' in 'hmm' variants against time."""
import re
import pandas as pd
import plotly.express as px

df = pd.read_csv("{active_ds.relative_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

rows = []
pat = re.compile(r"\\bh(m+)\\b", re.IGNORECASE)
for _, r in df.iterrows():
    text = str(r.get("text", ""))
    for m in pat.finditer(text):
        rows.append({{
            "timestamp": r.get("timestamp"),
            "sender": r.get("sender", "All"),
            "token": m.group(0).lower(),
            "m_count": len(m.group(1)),
        }})

hmm_df = pd.DataFrame(rows)
hmm_df["timestamp"] = pd.to_datetime(hmm_df["timestamp"], errors="coerce")
hmm_df = hmm_df.dropna(subset=["timestamp"]).sort_values("timestamp")
print(f"Found {{len(hmm_df)}} occurrences | avg m = {{hmm_df['m_count'].mean():.2f}} | max m = {{hmm_df['m_count'].max()}}")

fig = px.scatter(hmm_df, x="timestamp", y="m_count", color="sender", hover_data=["token"],
                 title="Number of 'm' in 'hmm' vs Time")
fig.show()

# Weekly average trend
weekly = hmm_df.set_index("timestamp").resample("W")["m_count"].agg(["count", "mean", "max"]).reset_index()
weekly.round(2)
'''
                tabs_map["hmm_m_vs_time.py"] = {"path": "scripts/hmm_m_vs_time.py", "code": hmm_code, "dirty": True}
                st.session_state["active_tab"][project_id] = "hmm_m_vs_time.py"
                st.rerun()

    if st.session_state.get(f"lab_show_open_{project_id}", False):
        saved = rt.files.list_scripts(project_id)
        if saved:
            oc1, oc2 = st.columns([3, 1])
            picked = oc1.selectbox("Saved scripts", saved, key=f"lab_pick_{project_id}")
            if oc2.button("Load Script", use_container_width=True):
                content = rt.files.read_text(project_id, picked)
                tname = Path(picked).name
                tabs_map[tname] = {"path": picked, "code": content, "dirty": False}
                st.session_state["active_tab"][project_id] = tname
                st.session_state[f"lab_show_open_{project_id}"] = False
                st.rerun()
        else:
            st.caption("No saved scripts in `scripts/` yet.")

    tab_info = tabs_map[active_name]
    code_value = st.text_area(
        f"Editing {tab_info['path']}",
        value=tab_info["code"],
        height=340,
        key=f"lab_editor_{project_id}_{active_name}",
    )
    if code_value != tab_info["code"]:
        tab_info["code"] = code_value
        tab_info["dirty"] = True

    # Focused toolbar
    a1, a2, a3, a4, a5, a6 = st.columns([1.2, 0.9, 0.95, 1.0, 0.85, 1.3])
    run_btn = a1.button("▶ Run", type="primary", use_container_width=True)
    save_btn = a2.button("Save", use_container_width=True)
    clear_btn = a3.button("Clear", use_container_width=True)
    restart_btn = a4.button("Restart", use_container_width=True)
    stop_btn = a5.button("Stop", use_container_width=True)
    a6.caption(f"Kernel: **{kstatus.state}** · In `[{kstatus.execution_count}]`")

    if save_btn:
        rel = rt.files.write_text(project_id, tab_info["path"], code_value, overwrite=True)
        tab_info["path"] = rel
        tab_info["dirty"] = False
        st.success(f"Saved `{rel}`")

    if clear_btn:
        st.session_state["last_execution"].pop(project_id, None)
        st.rerun()

    if restart_btn:
        with st.spinner("Restarting kernel..."):
            rt.kernels.restart(project_id)
        st.rerun()

    if stop_btn:
        rt.kernels.interrupt(project_id)
        st.warning("Interrupt sent.")

    if run_btn:
        if code_value.strip():
            timeout = float(st.session_state.get("kernel_timeout", 60.0))
            with st.spinner("Running on persistent IPython kernel..."):
                res = rt.kernels.execute(project_id, code_value, timeout=timeout)
            st.session_state["last_execution"][project_id] = res.model_dump()
            st.rerun()

    # Execution output
    last_raw = st.session_state["last_execution"].get(project_id)
    if last_raw:
        st.markdown('<div class="tl-divider"></div>', unsafe_allow_html=True)
        res = ExecutionResult.model_validate(last_raw)
        st.caption(f"Status: **{res.status.upper()}** · `In [{res.execution_count}]` · {res.duration_ms:.1f} ms")
        if not res.outputs and not res.error_name:
            st.caption("Executed cleanly with no output.")
        for idx, item in enumerate(res.outputs):
            _render_output_item(item, f"lab_{res.execution_count}", idx)
        if res.status == "error" and not any(o.kind == "error" for o in res.outputs):
            st.error(f"**{res.error_name}**: {res.error_value}")
            if res.traceback:
                st.code("\n".join(res.traceback), language="text")

        with st.expander("Save run to Saved Analyses"):
            ec1, ec2 = st.columns([2, 2])
            ename = ec1.text_input("Experiment name", value=f"{Path(tab_info['path']).stem}_run_{res.execution_count}")
            edesc = ec2.text_input("Notes", placeholder="Observations or parameters")
            if st.button("Record Experiment", type="primary"):
                saved_rel = rt.files.write_text(project_id, tab_info["path"], tab_info["code"], overwrite=True)
                exp = rt.experiments.create_experiment(
                    project_id,
                    ExperimentCreate(
                        name=ename.strip() or "experiment",
                        description=edesc,
                        dataset_id=active_ds.id if active_ds else None,
                        script_path=saved_rel,
                        status="completed" if res.status == "ok" else "failed",
                        duration_ms=res.duration_ms,
                        stdout=res.stdout,
                        stderr=res.stderr,
                        error_text=f"{res.error_name}: {res.error_value}".strip(": "),
                    ),
                )
                st.success(f"Saved experiment **{exp.name}** (`{exp.id}`).")

    # Contextual drawers (collapsed by default so main workspace stays uncluttered)
    st.markdown('<div class="tl-divider"></div>', unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    with d1:
        with st.expander("Kernel variables"):
            if kstatus.alive:
                vars_list = rt.kernels.inspect_variables(project_id)
                if vars_list:
                    st.dataframe(pd.DataFrame(vars_list), use_container_width=True, hide_index=True, height=200)
                else:
                    st.caption("Namespace is empty.")
            else:
                st.caption("Kernel starts automatically on first Run.")
    with d2:
        with st.expander("Execution history"):
            logs = rt.kernels.list_logs(project_id, limit=20)
            if logs:
                st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True, height=200)
            else:
                st.caption("No executions recorded yet.")
