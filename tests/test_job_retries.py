"""Every Databricks job task runs at most once per run (silent failure #17).

On serverless compute, auto-optimization retries a failed task by default, and
``max_retries: 0`` does not turn that off. On 2026-12-04 the rehearsal's alert failure
(S15, run 231655495601542) was retried twice, and because the monthly notebook continues
from its saved tables, the retries ran months 11 to 28 instead of repeating months 2 to 10.
``disable_auto_optimization: true`` on each task turns it off
(https://docs.databricks.com/aws/en/jobs/configure-task, the retry policy's "Enable
serverless auto-optimization (may include additional retries)").
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

JOBS = sorted((Path(__file__).resolve().parents[1] / "databricks").glob("*job*.json"))


def test_there_are_job_files() -> None:
    assert len(JOBS) >= 3


@pytest.mark.parametrize("path", JOBS, ids=lambda p: p.name)
def test_every_task_turns_off_serverless_auto_optimization(path: Path) -> None:
    tasks = json.loads(path.read_text(encoding="utf-8"))["tasks"]
    assert tasks, f"{path.name} has no tasks"
    # A condition task runs no compute and takes no retry settings (Jobs API: condition tasks
    # do not support retries), so it is the one task type left out.
    runs = [t for t in tasks if "condition_task" not in t]
    missing = [t["task_key"] for t in runs if t.get("disable_auto_optimization") is not True]
    assert not missing, f"{path.name}: tasks without disable_auto_optimization: true: {missing}"
