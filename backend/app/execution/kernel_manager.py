"""Persistent IPython kernel manager per project using jupyter_client + ZeroMQ."""
from __future__ import annotations

import atexit
import os
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from jupyter_client import KernelManager

from backend.app.core.config import Settings
from backend.app.core.database import Database
from backend.app.execution.outputs import parse_display_bundle, strip_ansi, truncate_text
from backend.app.models.schemas import ExecutionResult, KernelStatus, OutputItem
from backend.app.services.project_service import ProjectService

_BOOTSTRAP_CODE = r"""
import os as _tl_os, json as _tl_json
try:
    import matplotlib
    matplotlib.use("module://matplotlib_inline.backend_inline")
    _tl_ip = get_ipython()
    if _tl_ip is not None:
        _tl_ip.run_line_magic("matplotlib", "inline")
except Exception:
    try:
        import matplotlib
        matplotlib.use("Agg")
    except Exception:
        pass

# Configure Plotly to emit clean inline JSON bundles over IOPub
try:
    import plotly.io as _tl_pio
    from plotly.io._base_renderers import ExternalRenderer as _TL_BaseRenderer
    from IPython.display import display as _tl_display

    class _TextLabPlotlyRenderer(_TL_BaseRenderer):
        def render(self, fig_dict):
            _safe = _tl_json.loads(_tl_pio.to_json(fig_dict))
            _tl_display({"application/vnd.plotly.v1+json": _safe}, raw=True)

    _tl_pio.renderers["textlab"] = _TextLabPlotlyRenderer()
    _tl_pio.renderers.default = "textlab"
except Exception:
    pass

# Structured DataFrame MIME representation for fast interactive table rendering
try:
    import pandas as _tl_pd
    _tl_ip = get_ipython()
    if _tl_ip is not None:
        _TL_MAX_ROWS = __TL_MAX_ROWS__
        _TL_MAX_COLS = __TL_MAX_COLS__

        def _tl_df_formatter(df):
            try:
                rows, cols = df.shape
                sub = df.iloc[:_TL_MAX_ROWS, :_TL_MAX_COLS].copy()
                # Convert index if meaningful
                if not isinstance(sub.index, _tl_pd.RangeIndex):
                    sub = sub.reset_index()
                records = _tl_json.loads(sub.to_json(orient="records", date_format="iso", default_handler=str))
                return _tl_json.dumps({
                    "shape": [int(rows), int(cols)],
                    "columns": [str(c) for c in sub.columns],
                    "dtypes": {str(k): str(v) for k, v in sub.dtypes.items()},
                    "records": records,
                    "truncated_rows": int(rows) > _TL_MAX_ROWS,
                    "truncated_cols": int(cols) > _TL_MAX_COLS,
                })
            except Exception:
                return None

        from IPython.core.formatters import BaseFormatter as _TL_BaseFormatter
        _fmt = _tl_ip.display_formatter.formatters.get("application/vnd.textlab.dataframe+json")
        if _fmt is None:
            _fmt = _TL_BaseFormatter(format_type="application/vnd.textlab.dataframe+json")
            _tl_ip.display_formatter.formatters["application/vnd.textlab.dataframe+json"] = _fmt
        _fmt.for_type(_tl_pd.DataFrame, _tl_df_formatter)
except Exception:
    pass

# Also register Plotly Figure display for bare trailing `fig` expressions
try:
    import plotly.graph_objects as _tl_go
    from IPython.core.formatters import BaseFormatter as _TL_BaseFormatter
    _tl_ip = get_ipython()
    if _tl_ip is not None:
        _pfmt = _tl_ip.display_formatter.formatters.get("application/vnd.plotly.v1+json")
        if _pfmt is None:
            _pfmt = _TL_BaseFormatter(format_type="application/vnd.plotly.v1+json")
            _tl_ip.display_formatter.formatters["application/vnd.plotly.v1+json"] = _pfmt
        _pfmt.for_type(_tl_go.Figure, lambda fig: _tl_json.loads(fig.to_json()))
except Exception:
    pass

# Clean private helper names out of top-level interactive confusion while keeping callbacks alive
def _textlab_list_vars():
    _skip = {"In", "Out", "get_ipython", "exit", "quit", "open"}
    _out = []
    for _k, _v in list(globals().items()):
        if _k.startswith("_") or _k in _skip:
            continue
        if isinstance(_v, type(_tl_os)):
            continue
        if callable(_v) and getattr(_v, "__module__", "") == "__main__":
            _out.append({"name": _k, "type": "function", "preview": "def " + _k + "(...)"})
            continue
        if callable(_v) and type(_v).__name__ in ("type", "builtin_function_or_method"):
            continue
        _shape = getattr(_v, "shape", None)
        _info = f"shape={_shape}" if _shape is not None else (
            f"len={len(_v)}" if hasattr(_v, "__len__") and not isinstance(_v, (str, bytes)) else repr(_v)[:80]
        )
        _out.append({"name": _k, "type": type(_v).__name__, "preview": str(_info)[:100]})
    return _tl_json.dumps(sorted(_out, key=lambda x: x["name"].lower()))
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ProjectKernelSession:
    """Wraps one isolated IPython kernel subprocess bound to a single project cwd."""

    def __init__(self, project_id: str, cwd: Path, settings: Settings) -> None:
        self.project_id = project_id
        self.cwd = cwd.resolve()
        self.settings = settings
        self.lock = threading.RLock()
        self.km: KernelManager | None = None
        self.kc: Any = None
        self.state: str = "stopped"
        self.execution_count: int = 0

    def is_alive(self) -> bool:
        return self.km is not None and self.km.is_alive()

    def start(self) -> None:
        with self.lock:
            if self.is_alive():
                return
            self.cwd.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["MPLBACKEND"] = "Agg"

            # Spawn a Python kernel using the active interpreter so installed NLP libraries match
            self.km = KernelManager(kernel_name="python3")
            self.km.kernel_cmd = [
                sys.executable,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ]
            self.km.start_kernel(cwd=str(self.cwd), env=env)
            self.kc = self.km.client()
            self.kc.start_channels()
            self.kc.wait_for_ready(timeout=25)
            self.state = "idle"
            self.execution_count = 0

            bootstrap = (
                _BOOTSTRAP_CODE
                .replace("__TL_MAX_ROWS__", str(self.settings.max_dataframe_preview_rows))
                .replace("__TL_MAX_COLS__", str(self.settings.max_dataframe_preview_cols))
            )
            self._run_silent(bootstrap, timeout=15.0)
            # Ensure cwd is explicitly set inside kernel process
            self._run_silent(f"import os; os.chdir({str(self.cwd)!r})", timeout=5.0)

    def _run_silent(self, code: str, timeout: float = 10.0) -> str:
        if self.kc is None:
            return ""
        msg_id = self.kc.execute(code, silent=True, store_history=False)
        deadline = time.monotonic() + timeout
        result_text = ""
        while time.monotonic() < deadline:
            try:
                msg = self.kc.get_iopub_msg(timeout=0.25)
            except queue.Empty:
                continue
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            mtype = msg.get("msg_type")
            content = msg.get("content", {})
            if mtype == "stream" and content.get("name") == "stdout":
                result_text += content.get("text", "")
            elif mtype == "execute_result":
                result_text += str(content.get("data", {}).get("text/plain", ""))
            elif mtype == "status" and content.get("execution_state") == "idle":
                break
        return result_text

    def execute(
        self,
        code: str,
        timeout: float | None = None,
        on_output: Callable[[OutputItem], None] | None = None,
    ) -> ExecutionResult:
        eff_timeout = timeout or self.settings.default_execution_timeout
        with self.lock:
            if not self.is_alive():
                self.start()
            assert self.kc is not None

            t0 = time.perf_counter()
            self.state = "busy"
            stdout_parts: list[str] = []
            stderr_parts: list[str] = []
            outputs: list[OutputItem] = []
            error_name = ""
            error_value = ""
            traceback_lines: list[str] = []
            status: str = "ok"
            exec_count = self.execution_count

            msg_id = self.kc.execute(code, silent=False, store_history=True)
            deadline = time.monotonic() + eff_timeout
            got_idle = False
            got_reply = False

            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        status = "timeout"
                        error_name = "ExecutionTimeout"
                        error_value = f"Execution exceeded timeout of {eff_timeout:.1f}s."
                        self.interrupt()
                        break

                    # Drain IOPub messages
                    try:
                        msg = self.kc.get_iopub_msg(timeout=min(0.15, max(0.02, remaining)))
                        if msg.get("parent_header", {}).get("msg_id") == msg_id:
                            mtype = msg.get("msg_type")
                            content = msg.get("content", {})
                            if mtype == "execute_input":
                                exec_count = int(content.get("execution_count", exec_count))
                            elif mtype == "stream":
                                name = content.get("name", "stdout")
                                text = content.get("text", "")
                                if name == "stderr":
                                    stderr_parts.append(text)
                                    item = OutputItem(kind="stderr", data=text)
                                else:
                                    stdout_parts.append(text)
                                    item = OutputItem(kind="stdout", data=text)
                                outputs.append(item)
                                if on_output:
                                    on_output(item)
                            elif mtype in ("display_data", "execute_result"):
                                parsed = parse_display_bundle(
                                    content.get("data", {}),
                                    content.get("metadata", {}),
                                )
                                for item in parsed:
                                    outputs.append(item)
                                    if on_output:
                                        on_output(item)
                            elif mtype == "error":
                                status = "error"
                                error_name = str(content.get("ename", "Error"))
                                error_value = strip_ansi(str(content.get("evalue", "")))
                                traceback_lines = [strip_ansi(ln) for ln in content.get("traceback", [])]
                                item = OutputItem(
                                    kind="error",
                                    data={
                                        "ename": error_name,
                                        "evalue": error_value,
                                        "traceback": traceback_lines,
                                    },
                                )
                                outputs.append(item)
                                if on_output:
                                    on_output(item)
                            elif mtype == "status" and content.get("execution_state") == "idle":
                                got_idle = True
                    except queue.Empty:
                        pass

                    # Check shell reply
                    if not got_reply:
                        try:
                            reply = self.kc.get_shell_msg(timeout=0.01)
                            if reply.get("parent_header", {}).get("msg_id") == msg_id:
                                got_reply = True
                                rcontent = reply.get("content", {})
                                if rcontent.get("execution_count") is not None:
                                    exec_count = int(rcontent["execution_count"])
                                if rcontent.get("status") == "error" and status == "ok":
                                    status = "error"
                                    error_name = str(rcontent.get("ename", "Error"))
                                    error_value = strip_ansi(str(rcontent.get("evalue", "")))
                                    traceback_lines = [
                                        strip_ansi(ln) for ln in rcontent.get("traceback", [])
                                    ]
                        except queue.Empty:
                            pass

                    if got_idle and got_reply:
                        break
            finally:
                self.execution_count = max(self.execution_count, exec_count)
                self.state = "idle" if self.is_alive() else "stopped"

            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ExecutionResult(
                project_id=self.project_id,
                status=status,  # type: ignore[arg-type]
                execution_count=self.execution_count,
                duration_ms=duration_ms,
                stdout=truncate_text("".join(stdout_parts), self.settings.max_output_text_chars),
                stderr=truncate_text("".join(stderr_parts), self.settings.max_output_text_chars),
                error_name=error_name,
                error_value=error_value,
                traceback=traceback_lines,
                outputs=outputs,
            )

    def inspect_variables(self) -> list[dict[str, str]]:
        import json

        with self.lock:
            if not self.is_alive():
                return []
            raw = self._run_silent("print(_textlab_list_vars())", timeout=5.0).strip()
            if not raw:
                return []
            try:
                return json.loads(raw.splitlines()[-1])
            except Exception:
                return []

    def interrupt(self) -> None:
        if self.km is not None and self.km.is_alive():
            try:
                self.km.interrupt_kernel()
            except Exception:
                pass

    def restart(self) -> None:
        with self.lock:
            self.shutdown()
            self.start()

    def status(self) -> KernelStatus:
        alive = self.is_alive()
        pid = None
        if alive and self.km is not None and self.km.provisioner is not None:
            pid = getattr(self.km.provisioner, "pid", None)
        return KernelStatus(
            project_id=self.project_id,
            alive=alive,
            state=self.state if alive else "stopped",
            pid=pid,
            execution_count=self.execution_count,
            python_executable=sys.executable,
            cwd=str(self.cwd),
        )

    def shutdown(self) -> None:
        with self.lock:
            try:
                if self.kc is not None:
                    self.kc.stop_channels()
            except Exception:
                pass
            try:
                if self.km is not None and self.km.is_alive():
                    self.km.shutdown_kernel(now=True)
            except Exception:
                pass
            self.kc = None
            self.km = None
            self.state = "stopped"


class KernelPool:
    """Registry managing isolated persistent IPython kernels across projects."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        project_service: ProjectService,
    ) -> None:
        self.settings = settings
        self.db = db
        self.projects = project_service
        self._sessions: dict[str, ProjectKernelSession] = {}
        self._pool_lock = threading.RLock()
        atexit.register(self.shutdown_all)

    def get_session(self, project_id: str) -> ProjectKernelSession:
        with self._pool_lock:
            session = self._sessions.get(project_id)
            if session is None:
                cwd = self.projects.project_root(project_id)
                session = ProjectKernelSession(project_id, cwd, self.settings)
                self._sessions[project_id] = session
            return session

    def start(self, project_id: str) -> KernelStatus:
        session = self.get_session(project_id)
        session.start()
        return session.status()

    def execute(
        self,
        project_id: str,
        code: str,
        timeout: float | None = None,
        on_output: Callable[[OutputItem], None] | None = None,
    ) -> ExecutionResult:
        session = self.get_session(project_id)
        result = session.execute(code, timeout=timeout, on_output=on_output)
        self._log_execution(project_id, code, result)
        return result

    def _log_execution(self, project_id: str, code: str, result: ExecutionResult) -> None:
        preview = code.strip().replace("\r\n", "\n")[:240]
        err_summary = f"{result.error_name}: {result.error_value}" if result.error_name else ""
        try:
            with self.db.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO execution_logs (
                        project_id, execution_count, code_preview, status,
                        duration_ms, error_summary, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        result.execution_count,
                        preview,
                        result.status,
                        result.duration_ms,
                        err_summary[:300],
                        _utc_now(),
                    ),
                )
        except Exception:
            pass

    def list_logs(self, project_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, execution_count, code_preview, status, duration_ms, error_summary, created_at
                FROM execution_logs
                WHERE project_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (project_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def status(self, project_id: str) -> KernelStatus:
        with self._pool_lock:
            session = self._sessions.get(project_id)
            if session is None:
                cwd = self.projects.project_root(project_id)
                return KernelStatus(
                    project_id=project_id,
                    alive=False,
                    state="stopped",
                    pid=None,
                    execution_count=0,
                    python_executable=sys.executable,
                    cwd=str(cwd),
                )
            return session.status()

    def inspect_variables(self, project_id: str) -> list[dict[str, str]]:
        with self._pool_lock:
            session = self._sessions.get(project_id)
            return session.inspect_variables() if session and session.is_alive() else []

    def interrupt(self, project_id: str) -> None:
        with self._pool_lock:
            session = self._sessions.get(project_id)
            if session:
                session.interrupt()

    def restart(self, project_id: str) -> KernelStatus:
        session = self.get_session(project_id)
        session.restart()
        return session.status()

    def shutdown_project(self, project_id: str) -> None:
        with self._pool_lock:
            session = self._sessions.pop(project_id, None)
        if session:
            session.shutdown()

    def active_count(self) -> int:
        with self._pool_lock:
            return sum(1 for s in self._sessions.values() if s.is_alive())

    def shutdown_all(self) -> None:
        with self._pool_lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            session.shutdown()
