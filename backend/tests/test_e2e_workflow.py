"""End-to-end 10-step research workflow integration test."""
from __future__ import annotations

from backend.app.intelligence.expressions import track_expressions
from backend.app.intelligence.overview import compute_overview
from backend.app.models.schemas import (
    DatasetFilterRequest,
    PreprocessingConfig,
    ProjectCreate,
)
from backend.app.preprocessing.pipeline import run_preprocessing
from backend.tests.conftest import make_zip


def test_complete_research_workflow_with_kernel(runtime):
    # 1. Create project & import ZIP with sender + timestamp
    proj = runtime.projects.create_project(ProjectCreate(name="e2e_study"))
    csv_text = (
        "id,sender,timestamp,message\n"
        "1,Alice,2025-01-05 10:00:00,hmm check the report https://a.test 😊\n"
        "2,Bob,2025-01-05 10:04:00,okay great report thanks!\n"
        "3,Alice,2025-02-10 15:00:00,hmmm let us review the final draft\n"
        "4,Bob,2025-03-01 09:00:00,no update yet\n"
    )
    zip_bytes = make_zip({"chat.csv": csv_text})

    # 2. Register raw dataset
    raw_ds, errs = runtime.ingestion.ingest_zip_direct(
        proj.id, "chat_raw", zip_bytes, "chat.zip", ["chat.csv"],
        text_field="message", doc_id_field="id", sender_field="sender", timestamp_field="timestamp",
    )
    assert not errs
    assert raw_ds.stage == "raw" and raw_ds.num_documents == 4

    # 3 & 4. Filter participant + date range
    flt_ds = runtime.datasets.save_filtered_subset(
        raw_ds.id,
        "alice_jan_feb",
        DatasetFilterRequest(
            selected_participants=["Alice"],
            start_date="2025-01-01",
            end_date="2025-02-28",
        ),
    )
    assert flt_ds.stage == "filtered" and flt_ds.num_documents == 2

    # 5 & 6. Statistics & expression tracking on filtered dataset
    flt_df = runtime.datasets.load_dataframe(flt_ds.id)
    ov = compute_overview(flt_df, sender_col=flt_ds.sender_field, timestamp_col=flt_ds.timestamp_field)
    assert ov["total_documents"] == 2
    assert ov["unique_participants"] == 1
    ex = track_expressions(flt_df, ["hmm", "hmmm"], sender_col=flt_ds.sender_field, timestamp_col=flt_ds.timestamp_field)
    assert sum(r["total_occurrences"] for r in ex["summary"]) == 2

    # 7 & 8. Preprocess text & save processed dataset version
    pp_df, report = run_preprocessing(
        flt_df, PreprocessingConfig(lowercase=True, url_mode="remove", emoji_mode="remove")
    )
    proc_ds = runtime.datasets.register_dataframe(
        proj.id, "alice_clean", pp_df, f"preprocessed_from_{flt_ds.name}", "processed",
        stage="processed", sender_field=flt_ds.sender_field, timestamp_field=flt_ds.timestamp_field,
        parent_dataset_id=flt_ds.id, processing_meta=report["config"],
    )
    assert proc_ds.stage == "processed"
    assert [d.stage for d in runtime.datasets.get_lineage(proc_ds.id)] == ["raw", "filtered", "processed"]

    # 9 & 10. Load processed dataset in persistent IPython kernel & generate visualization
    try:
        r1 = runtime.kernels.execute(
            proj.id,
            f'import pandas as pd\ndf = pd.read_csv("{proc_ds.relative_path}")\nprint(len(df))',
        )
        assert r1.status == "ok" and "2" in r1.stdout

        r2 = runtime.kernels.execute(
            proj.id,
            "import matplotlib.pyplot as plt\n"
            "fig, ax = plt.subplots()\n"
            "df['text'].str.len().plot.bar(ax=ax)\n"
            "plt.show()\n",
        )
        assert r2.status == "ok"
        assert any(o.kind == "image_png" for o in r2.outputs)
    finally:
        runtime.kernels.shutdown_all()
