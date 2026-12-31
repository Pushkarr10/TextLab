"""Python Code Laboratory view: multi-tab editor + persistent kernel + insights + bottom logs."""
from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.app.models.schemas import ExecutionResult, ExperimentCreate, OutputItem
from backend.app.services.runtime import TextLabRuntime
from backend.app.services.templates import get_template, list_templates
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
            f"DataFrame preview: {shape[0]:,} rows × {shape[1]:,} cols"
            + (" (truncated for display)" if payload.get("truncated_rows") or payload.get("truncated_cols") else "")
        )
        st.dataframe(pd.DataFrame(records), use_container_width=True, height=300)
    elif item.kind == "image_png":
        raw = base64.b64decode(item.data) if isinstance(item.data, str) else item.data
        st.image(BytesIO(raw), use_container_width=False)
    elif item.kind == "plotly":
        fig = go.Figure(item.data)
        st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_plotly_{idx}")
    elif item.kind == "html":
        st.components.v1.html(str(item.data), height=320, scrolling=True)
    elif item.kind == "error":
        data = item.data
        tb = "\n".join(data.get("traceback", []))
        st.error(f"**{data.get('ename', 'Error')}**: {data.get('evalue', '')}")
        if tb:
            st.code(tb, language="text")


def render_code_lab(rt: TextLabRuntime, project_id: str) -> None:
    tabs_map = get_project_tabs(project_id)
    tab_names = list(tabs_map.keys())
    active_name = st.session_state["active_tab"].get(project_id, tab_names[0])
    if active_name not in tabs_map:
        active_name = tab_names[0]
        st.session_state["active_tab"][project_id] = active_name

    kstatus = rt.kernels.status(project_id)
    badge_cls = "tl-badge-ok" if kstatus.alive else "tl-badge-warn"
    badge_txt = f"Kernel: {kstatus.state.upper()}" + (f" (PID {kstatus.pid})" if kstatus.pid else "")

    st.markdown(
        f"""
        <div class="tl-header">
            <div>
                <h3 style="margin:0;">Python Code Laboratory</h3>
                <span class="tl-muted">Persistent IPython kernel · variables survive across runs · relative paths point to project root</span>
            </div>
            <div>
                <span class="tl-badge {badge_cls}">{badge_txt}</span>
                <span class="tl-badge tl-badge-accent">In [{kstatus.execution_count}]</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Central workspace + Right insights panel
    center_col, right_col = st.columns([3.1, 1.15], gap="medium")

    with center_col:
        # Tab strip controls
        ctrl_cols = st.columns([2.2, 1.4, 0.9, 0.9, 1.0])
        with ctrl_cols[0]:
            chosen_tab = st.selectbox(
                "Open tab",
                options=tab_names,
                index=tab_names.index(active_name),
                label_visibility="collapsed",
                key=f"tab_sel_{project_id}",
            )
            if chosen_tab != active_name:
                st.session_state["active_tab"][project_id] = chosen_tab
                active_name = chosen_tab
        with ctrl_cols[1]:
            new_script_name = st.text_input(
                "New tab filename",
                placeholder="new_script.py",
                label_visibility="collapsed",
                key=f"new_tab_name_{project_id}",
            )
        with ctrl_cols[2]:
            if st.button("New Tab", use_container_width=True):
                fname = (new_script_name.strip() or f"script_{len(tabs_map)+1}.py")
                if not fname.endswith(".py"):
                    fname += ".py"
                tabs_map[fname] = {
                    "path": f"scripts/{fname}",
                    "code": "# Write your custom NLP experiment below\n",
                    "dirty": True,
                }
                st.session_state["active_tab"][project_id] = fname
                st.rerun()
        with ctrl_cols[3]:
            if st.button("Open Saved", use_container_width=True):
                st.session_state[f"show_open_{project_id}"] = not st.session_state.get(
                    f"show_open_{project_id}", False
                )
        with ctrl_cols[4]:
            if len(tab_names) > 1 and st.button("Close Tab", use_container_width=True):
                tabs_map.pop(active_name, None)
                st.session_state["active_tab"][project_id] = next(iter(tabs_map))
                st.rerun()

        if st.session_state.get(f"show_open_{project_id}", False):
            saved_scripts = rt.files.list_scripts(project_id)
            if saved_scripts:
                oc1, oc2 = st.columns([3, 1])
                picked = oc1.selectbox("Saved scripts in scripts/", saved_scripts, key=f"pick_saved_{project_id}")
                if oc2.button("Load", use_container_width=True):
                    content = rt.files.read_text(project_id, picked)
                    tname = Path(picked).name
                    tabs_map[tname] = {"path": picked, "code": content, "dirty": False}
                    st.session_state["active_tab"][project_id] = tname
                    st.session_state[f"show_open_{project_id}"] = False
                    st.rerun()
            else:
                st.info("No saved `.py` files in `scripts/` yet.")

        tab_info = tabs_map[active_name]
        code_value = st.text_area(
            f"Editor — {tab_info['path']}",
            value=tab_info["code"],
            height=340,
            key=f"code_area_{project_id}_{active_name}",
            help="Write standard Python. Variables created here stay in memory across runs.",
        )
        if code_value != tab_info["code"]:
            tab_info["code"] = code_value
            tab_info["dirty"] = True

        # Action toolbar
        a1, a2, a3, a4, a5 = st.columns([1.2, 1.0, 1.0, 1.15, 1.1])
        run_clicked = a1.button("▶ Run Code", type="primary", use_container_width=True)
        save_clicked = a2.button("Save Script", use_container_width=True)
        clear_clicked = a3.button("Clear Output", use_container_width=True)
        restart_clicked = a4.button("Restart Kernel", use_container_width=True)
        stop_clicked = a5.button("Stop / Interrupt", use_container_width=True)

        if save_clicked:
            saved_rel = rt.files.write_text(project_id, tab_info["path"], code_value, overwrite=True)
            tab_info["path"] = saved_rel
            tab_info["dirty"] = False
            st.success(f"Saved `{saved_rel}`")

        if clear_clicked:
            st.session_state["last_execution"].pop(project_id, None)
            st.rerun()

        if restart_clicked:
            with st.spinner("Restarting isolated kernel..."):
                rt.kernels.restart(project_id)
            st.success("Kernel restarted. Variables cleared.")
            st.rerun()

        if stop_clicked:
            rt.kernels.interrupt(project_id)
            st.warning("Interrupt signal sent to kernel.")

        if run_clicked:
            if not code_value.strip():
                st.warning("Editor is empty.")
            else:
                timeout = float(st.session_state.get("kernel_timeout", 60.0))
                with st.spinner("Executing on persistent IPython kernel..."):
                    result = rt.kernels.execute(project_id, code_value, timeout=timeout)
                st.session_state["last_execution"][project_id] = result.model_dump()
                hist = st.session_state["execution_history"].setdefault(project_id, [])
                hist.insert(0, result.model_dump())
                del hist[25:]
                st.rerun()

        # Output area
        st.markdown("#### Execution Output")
        last_raw = st.session_state["last_execution"].get(project_id)
        if last_raw:
            res = ExecutionResult.model_validate(last_raw)
            status_cls = (
                "tl-badge-ok" if res.status == "ok"
                else ("tl-badge-warn" if res.status in ("timeout", "interrupted") else "tl-badge-err")
            )
            st.markdown(
                f'<span class="tl-badge {status_cls}">Status: {res.status.upper()}</span> '
                f'<span class="tl-badge">In [{res.execution_count}]</span> '
                f'<span class="tl-badge">{res.duration_ms:.1f} ms</span>',
                unsafe_allow_html=True,
            )
            if not res.outputs and not res.error_name:
                st.caption("Executed successfully with no display output.")
            for idx, item in enumerate(res.outputs):
                _render_output_item(item, f"exec_{res.execution_count}", idx)

            if res.status == "error" and not any(o.kind == "error" for o in res.outputs):
                st.error(f"**{res.error_name}**: {res.error_value}")
                if res.traceback:
                    st.code("\n".join(res.traceback), language="text")

            # Quick log-as-experiment bar
            with st.expander("Save this run as an Experiment"):
                datasets = rt.datasets.list_datasets(project_id)
                ds_opts = {"(None)": None, **{f"{d.name} ({d.num_documents} docs)": d.id for d in datasets}}
                ec1, ec2 = st.columns([2, 1.5])
                exp_name = ec1.text_input("Experiment name", value=f"{Path(tab_info['path']).stem}_run_{res.execution_count}")
                exp_ds_label = ec2.selectbox("Associated dataset", list(ds_opts.keys()))
                exp_desc = st.text_input("Description", placeholder="Notes, parameters, or observations...")
                if st.button("Record Experiment"):
                    saved_rel = rt.files.write_text(project_id, tab_info["path"], tab_info["code"], overwrite=True)
                    tab_info["dirty"] = False
                    exp = rt.experiments.create_experiment(
                        project_id,
                        ExperimentCreate(
                            name=exp_name,
                            description=exp_desc,
                            dataset_id=ds_opts[exp_ds_label],
                            script_path=saved_rel,
                            status="completed" if res.status == "ok" else "failed",
                            duration_ms=res.duration_ms,
                            stdout=res.stdout,
                            stderr=res.stderr,
                            error_text=f"{res.error_name}: {res.error_value}".strip(": "),
                        ),
                    )
                    st.success(f"Recorded experiment `{exp.name}` ({exp.id}).")
        else:
            st.info("Press **Run Code** to execute Python in this project's persistent IPython kernel.")

    # Right Insights Panel
    with right_col:
        st.markdown("#### Insights Panel")
        datasets = rt.datasets.list_datasets(project_id)
        active_ds = None
        if datasets:
            ds_ids = [d.id for d in datasets]
            cur_id = st.session_state.get("active_dataset_id")
            if cur_id not in ds_ids:
                cur_id = ds_ids[0]
                st.session_state["active_dataset_id"] = cur_id
            active_ds = next(d for d in datasets if d.id == cur_id)
            st.markdown(
                f"""
                <div class="tl-card">
                    <div class="tl-kpi-label">Active Dataset</div>
                    <div style="font-weight:700; margin-bottom:4px;">{active_ds.name}</div>
                    <div class="tl-muted"><code>{active_ds.relative_path}</code></div>
                    <hr style="border-color:#283140; margin:8px 0;">
                    <div class="tl-muted">Docs: <b>{active_ds.num_documents:,}</b> · Vocab: <b>{active_ds.stats.unique_vocab_estimate:,}</b></div>
                    <div class="tl-muted">Avg words: <b>{active_ds.stats.avg_word_count}</b></div>
                    <div class="tl-muted">Min / Max words: <b>{active_ds.stats.min_word_count} / {active_ds.stats.max_word_count}</b></div>
                    <div class="tl-muted">Duplicates: <b>{active_ds.stats.duplicate_documents}</b> ({active_ds.stats.duplicate_rate}%)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Insert Load Snippet", use_container_width=True):
                snippet = f'\nimport pandas as pd\ndf = pd.read_csv("{active_ds.relative_path}")\ndf.head()\n'
                tabs_map[active_name]["code"] = tabs_map[active_name]["code"].rstrip() + "\n" + snippet
                tabs_map[active_name]["dirty"] = True
                st.rerun()
        else:
            st.markdown(
                '<div class="tl-card"><div class="tl-kpi-label">Active Dataset</div>'
                '<div class="tl-muted">No datasets yet. Import a ZIP in <b>Ingestion</b>.</div></div>',
                unsafe_allow_html=True,
            )

        # Starter templates loader
        with st.expander("NLP Starter Templates (12)", expanded=False):
            tpl_list = list_templates()
            chosen_tpl = st.selectbox("Template", tpl_list, key=f"tpl_sel_{project_id}")
            if st.button("Open Template in Tab", use_container_width=True):
                content = get_template(chosen_tpl)
                tabs_map[chosen_tpl] = {"path": f"scripts/{chosen_tpl}", "code": content, "dirty": True}
                st.session_state["active_tab"][project_id] = chosen_tpl
                st.rerun()

        # Live kernel variable inspector
        with st.expander("Kernel Variables", expanded=True):
            if kstatus.alive:
                vars_list = rt.kernels.inspect_variables(project_id)
                if vars_list:
                    st.dataframe(pd.DataFrame(vars_list), use_container_width=True, hide_index=True, height=200)
                else:
                    st.caption("Namespace is empty.")
            else:
                st.caption("Kernel not started yet. Runs automatically on first execute.")

        # Quick kernel lifecycle note
        st.markdown(
            f"""
            <div class="tl-card">
                <div class="tl-kpi-label">Kernel Environment</div>
                <div class="tl-muted">State: <b>{kstatus.state}</b></div>
                <div class="tl-muted">Executions: <b>{kstatus.execution_count}</b></div>
                <div class="tl-muted">CWD: <code>{Path(kstatus.cwd).name}/</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Bottom Panel: Execution logs & terminal diagnostics
    with st.expander("Execution Logs & Kernel History", expanded=False):
        logs = rt.kernels.list_logs(project_id, limit=25)
        if logs:
            st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True, height=200)
        else:
            st.caption("No executions recorded for this project yet.")
