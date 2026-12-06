"""Backlog item 16: shadow scoring (cdm.shadow and databricks/shadow_scoring_job.json)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cdm.shadow import compare
from cdm.splits import CLASSES

REPO = Path(__file__).resolve().parents[1]
MEL, NV = CLASSES.index("mel"), CLASSES.index("nv")


def side(top: list[int], refer: list[bool], abstain: list[bool], shas: list[str]) -> dict[str, Any]:
    probs = np.full((len(top), len(CLASSES)), 0.01)
    probs[np.arange(len(top)), top] = 0.94
    return {"input_sha256": shas, "probs": probs, "refer_melanoma": refer, "abstain": abstain}


def test_compare_counts_agreement_and_flag_changes() -> None:
    shas = [f"{k:064x}" for k in range(4)]
    a = side([MEL, NV, NV, NV], [True, False, False, False], [False, False, True, False], shas)
    b = side([MEL, MEL, NV, NV], [True, True, False, False], [False, False, False, False], shas)
    out = compare(a, b)
    assert out["images"] == 4 and out["same_top_class"]["count"] == 3
    assert out["refer_melanoma"] == {
        "champion": 1, "challenger": 2, "challenger_only": 1, "champion_only": 0,
    }  # fmt: skip
    assert out["abstain"]["champion_only"] == 1
    assert out["top_class_counts"]["challenger"]["mel"] == 2
    assert out["labelled"]["labelled"] == 0 and "fewer than" in out["labelled"]["status"]


def test_compare_refuses_different_images() -> None:
    a = side([NV], [False], [False], ["aa" * 32])
    b = side([NV], [False], [False], ["bb" * 32])
    with pytest.raises(ValueError, match="same images"):
        compare(a, b)


def test_accuracy_only_from_at_least_100_labelled_images() -> None:
    n = 120
    shas = [f"{k:064x}" for k in range(n)]
    top_a = [MEL] * 60 + [NV] * 60
    top_b = [NV] * 60 + [NV] * 60
    a = side(top_a, [t == MEL for t in top_a], [False] * n, shas)
    b = side(top_b, [False] * n, [False] * n, shas)
    labels: list[str | None] = ["mel"] * 60 + ["nv"] * 50 + [None] * 10
    out = compare(a, b, labels)["labelled"]
    assert out["labelled"] == 110
    assert out["balanced_accuracy"] == {"champion": 1.0, "challenger": 0.5}
    assert out["melanomas"] == 60
    assert out["champion_melanomas_referred"] == 60 and out["challenger_melanomas_referred"] == 0


def test_the_job_is_one_cpu_task_that_never_touches_the_audit_table_or_the_champion() -> None:
    spec = json.loads((REPO / "databricks/shadow_scoring_job.json").read_text("utf-8"))
    assert "schedule" not in spec and spec["max_concurrent_runs"] == 1
    (task,) = spec["tasks"]
    assert "compute" not in task and task["max_retries"] == 0
    params = task["notebook_task"]["base_parameters"]
    source = (REPO / "databricks/notebooks/shadow_scoring.py").read_text("utf-8")
    widgets = set(re.findall(r'^\s+"(\w+)":', source.split("}.items():")[0], flags=re.M))
    assert set(params) <= widgets
    assert params["champion_bundle"] != params["challenger_bundle"]
    assert params["out"].startswith("/Volumes/workspace/cdm/raw/results/phase3/shadow")
    # The challenger's rows go only to the shadow table; the audit table is read, never written.
    writes = re.findall(r"saveAsTable\((\w+)\)", source)
    assert writes == ["SHADOW"]
    shadow_table = r'AUDIT, SHADOW = "[\w.]+", "workspace\.cdm\.gold_prediction_audit_shadow"'
    assert re.search(shadow_table, source)


def test_training_images_never_count_in_the_labelled_comparison() -> None:
    """Item 3's challenger trained on Buenos Aires images of replay months 5 to 9: scoring it on
    them would flatter it, so they (and their patients) are left out of the labelled block."""
    n = 150
    shas = [f"{k:064x}" for k in range(n)]
    a = side([NV] * n, [False] * n, [False] * n, shas)
    b = side([MEL] * 50 + [NV] * 100, [True] * 50 + [False] * 100, [False] * n, shas)
    labels: list[str | None] = [*(["mel"] * 50), *(["nv"] * 100)]
    out = compare(a, b, labels, exclude=[True] * 50 + [False] * 100)
    assert out["challenger_trained_on_or_same_patient"] == 50
    assert out["same_top_class"]["count"] == 100  # every image still counts here
    assert out["labelled"]["labelled"] == 100 and out["labelled"]["left_out_as_training"] == 50
    assert out["labelled"]["melanomas"] == 0
    with pytest.raises(ValueError, match="every image"):
        compare(a, b, labels, exclude=[True])
