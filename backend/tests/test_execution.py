"""Critical tests for persistent IPython kernel state, outputs, plots, and project isolation."""
from __future__ import annotations

from backend.app.models.schemas import ProjectCreate


def test_persistent_kernel_state_outputs_and_isolation(runtime):
    proj_a = runtime.projects.create_project(ProjectCreate(name="kernel_proj_a"))
    proj_b = runtime.projects.create_project(ProjectCreate(name="kernel_proj_b"))

    try:
        # 1. Variable persistence across sequential executions
        r1 = runtime.kernels.execute(proj_a.id, "documents = ['hello nlp', 'textlab rocks', 'local first']")
        assert r1.status == "ok", f"Unexpected error: {r1.error_name}: {r1.error_value}"

        r2 = runtime.kernels.execute(proj_a.id, "print(len(documents))")
        assert r2.status == "ok"
        assert "3" in r2.stdout

        # 2. Execution errors & tracebacks captured cleanly without killing kernel
        r_err = runtime.kernels.execute(proj_a.id, "1 / 0")
        assert r_err.status == "error"
        assert r_err.error_name == "ZeroDivisionError"
        assert len(r_err.traceback) > 0

        # Variable still alive after error!
        r_after = runtime.kernels.execute(proj_a.id, "print(documents[1])")
        assert r_after.status == "ok"
        assert "textlab rocks" in r_after.stdout

        # 3. Relative project working directory works
        r_cwd = runtime.kernels.execute(
            proj_a.id,
            "import os; print(os.path.isdir('data/processed'))",
        )
        assert r_cwd.status == "ok"
        assert "True" in r_cwd.stdout

        # 4. DataFrame structured output
        r_df = runtime.kernels.execute(
            proj_a.id,
            "import pandas as pd\ndf = pd.DataFrame({'doc': documents, 'n': [1, 2, 3]})\ndf",
        )
        assert r_df.status == "ok"
        df_items = [o for o in r_df.outputs if o.kind == "dataframe"]
        assert len(df_items) == 1
        assert df_items[0].data["shape"] == [3, 2]

        # 5. Matplotlib inline PNG figure output
        r_plot = runtime.kernels.execute(
            proj_a.id,
            "import matplotlib.pyplot as plt\n"
            "fig, ax = plt.subplots()\n"
            "ax.bar(['a', 'b'], [3, 5])\n"
            "plt.show()\n",
        )
        assert r_plot.status == "ok"
        assert any(o.kind == "image_png" for o in r_plot.outputs)

        # 6. Project isolation: proj_b MUST NOT see proj_a's variables
        r_iso = runtime.kernels.execute(proj_b.id, "print('documents' in globals())")
        assert r_iso.status == "ok"
        assert "False" in r_iso.stdout

        # 7. Restart clears kernel state
        runtime.kernels.restart(proj_a.id)
        r_reset = runtime.kernels.execute(proj_a.id, "print('documents' in globals())")
        assert r_reset.status == "ok"
        assert "False" in r_reset.stdout
    finally:
        runtime.kernels.shutdown_all()
