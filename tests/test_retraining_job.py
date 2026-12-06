"""Backlog item 17: the automated retraining job (databricks/retraining_job.json). A trigger
check on CPU decides; a condition task skips the GPU task when nothing triggered; every
challenger is bundled and registered without moving the champion alias; each run writes under
its own run ID, so a second run never meets the first's decision file."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
JOB = REPO / "databricks" / "retraining_job.json"
RUN = "{{job.run_id}}"


def job() -> dict[str, Any]:
    spec: dict[str, Any] = json.loads(JOB.read_text(encoding="utf-8"))
    return spec


def task(key: str) -> dict[str, Any]:
    return next(t for t in job()["tasks"] if t["task_key"] == key)


def params(key: str) -> dict[str, str]:
    values: dict[str, str] = task(key)["notebook_task"]["base_parameters"]
    return values


def widgets(notebook: str) -> set[str]:
    source = (REPO / "databricks" / "notebooks" / f"{notebook}.py").read_text(encoding="utf-8")
    block = source.split("}.items():")[0]
    return set(re.findall(r'^\s+"(\w+)":', block, flags=re.M))


def test_trigger_then_a_condition_then_one_gpu_task_then_cpu_tasks() -> None:
    spec = job()
    assert "schedule" not in spec and "trigger" not in spec  # started by hand until the owner says
    assert spec["max_concurrent_runs"] == 1
    tasks = spec["tasks"]
    keys = [t["task_key"] for t in tasks]
    assert keys == ["trigger_check", "triggered", "train_challenger", "serving_bundle", "register"]
    assert [t.get("depends_on") for t in tasks] == [
        None,
        [{"task_key": "trigger_check"}],
        [{"task_key": "triggered", "outcome": "true"}],
        [{"task_key": "train_challenger"}],
        [{"task_key": "serving_bundle"}],
    ]
    assert task("triggered")["condition_task"] == {
        "op": "EQUAL_TO",
        "left": "{{tasks.trigger_check.values.trigger}}",
        "right": "true",
    }
    gpu = [t["task_key"] for t in tasks if t.get("compute", {}).get("hardware_accelerator")]
    assert gpu == ["train_challenger"]
    assert task("train_challenger")["timeout_seconds"] <= 3600
    assert params("train_challenger")["deadline_minutes"] == "45"
    runs = [t for t in tasks if "condition_task" not in t]
    assert all(t["max_retries"] == 0 and t["retry_on_timeout"] is False for t in runs)
    condition = task("triggered")
    assert set(condition) == {"task_key", "depends_on", "condition_task"}  # no compute, no retries


def test_the_trigger_notebook_sets_the_values_the_job_reads() -> None:
    source = (REPO / "databricks/notebooks/retraining_trigger.py").read_text(encoding="utf-8")
    assert 'taskValues.set(key="trigger"' in source and 'taskValues.set(key="months"' in source
    assert params("train_challenger")["trigger_months"] == "{{tasks.trigger_check.values.months}}"


def test_every_parameter_is_a_widget_of_its_notebook() -> None:
    for t in job()["tasks"]:
        if "notebook_task" not in t:
            continue
        notebook = t["notebook_task"]["notebook_path"].rsplit("/", 1)[1]
        missing = set(t["notebook_task"]["base_parameters"]) - widgets(notebook)
        assert not missing, (t["task_key"], missing)


def test_each_run_writes_under_its_own_run_id_and_tasks_hand_over() -> None:
    train, bundle, register = (
        params("train_challenger"),
        params("serving_bundle"),
        params("register"),
    )
    for path in (train["out"], train["checkpoint_dir"], bundle["bundle_dir"]):
        assert RUN in path, path
    assert train["keep_checkpoints"] == "true"
    assert bundle["models_file"] == f"{train['out']}/challenger_models.json"
    assert register["bundle"] == bundle["bundle_dir"]
    assert register["evaluated_results"] == f"{bundle['out']}/results.json"
    assert register["decision_path"] == f"{train['out']}/decision.json"


def test_one_staging_serves_every_task_and_the_champion_is_never_touched() -> None:
    """Staged values are filled by scripts/stage_research_job.py before a deploy (the deploy
    refuses STAGE_FIRST); every task shares one wheel and one files_sha256 map."""
    tasks = [params(k) for k in ("trigger_check", "train_challenger", "serving_bundle", "register")]
    for p in tasks:
        assert {p[k] for k in ("code_version", "wheel", "wheel_sha256")} == {"STAGE_FIRST"}
    register = params("register")
    assert register["alias"] == "" and register["model_gen"]
    champion = ("/phase3/retrain/", "/phase3/serving", "/serving/d7191f4", "/phase3/challenger")
    for p in tasks:
        for value in p.values():
            assert not any(c in value for c in champion), value
