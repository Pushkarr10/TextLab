"""Tests for dataset registration, stats, duplicate detection, and non-destructive filtering."""
from __future__ import annotations

import pandas as pd

from backend.app.models.schemas import DatasetFilterRequest, ProjectCreate


def test_stats_duplicates_filtering_and_subset_creation(runtime):
    proj = runtime.projects.create_project(ProjectCreate(name="ds_proj"))
    df = pd.DataFrame(
        {
            "doc_id": ["1", "2", "3", "4", "5"],
            "text": [
                "alpha beta gamma",
                "alpha beta gamma",  # duplicate
                "   ",               # empty
                "neural networks learn representations",
                None,                # missing / empty
            ],
        }
    )

    ds = runtime.datasets.register_dataframe(
        project_id=proj.id,
        name="sample_corpus",
        df=df,
        original_filename="sample.csv",
        source_format="csv",
    )

    assert ds.num_documents == 5
    assert ds.stats.total_documents == 5
    assert ds.stats.empty_documents == 2
    assert ds.stats.duplicate_documents == 1
    assert ds.stats.missing_values == 1
    assert ds.stats.unique_vocab_estimate >= 7

    # Filter without empty & duplicates
    flt = DatasetFilterRequest(exclude_empty=True, exclude_duplicates=True)
    subset_df = runtime.datasets.filter_dataset(ds.id, flt)
    assert len(subset_df) == 2

    # Save subset as new immutable dataset
    sub_ds = runtime.datasets.save_filtered_subset(ds.id, "clean_subset", flt)
    assert sub_ds.id != ds.id
    assert sub_ds.num_documents == 2
    assert sub_ds.parent_dataset_id == ds.id
    assert sub_ds.relative_path.startswith("data/filtered/")

    # Original dataset must remain untouched
    orig_after = runtime.datasets.load_dataframe(ds.id)
    assert len(orig_after) == 5

    # Keyword + regex filtering
    kw = runtime.datasets.filter_dataset(ds.id, DatasetFilterRequest(search="neural"))
    assert len(kw) == 1
    rx = runtime.datasets.filter_dataset(ds.id, DatasetFilterRequest(search=r"alpha|neural", use_regex=True))
    assert len(rx) == 3

    # Manual row exclusion
    ex = runtime.datasets.filter_dataset(ds.id, DatasetFilterRequest(exclude_indices=[0, 1, 2, 4]))
    assert len(ex) == 1
    assert ex.iloc[0]["text"] == "neural networks learn representations"
