# Databricks notebook source
# MAGIC %md
# MAGIC # Backlog item 17: the retraining job's trigger check (CPU, first task)
# MAGIC Reads every month record in `gold_drift_monthly` and the months earlier retrainings
# MAGIC answered (`trigger_months` in `gold_model_decisions`), and applies
# MAGIC `cdm.promotion.trigger_check`: a month triggers when it alerted, its labels have arrived
# MAGIC (delayed accuracy from at least 100 labelled images), it scored Buenos Aires images (the
# MAGIC training task's own condition, so it never receives a month it refuses), and no retraining
# MAGIC answered it before.
# MAGIC It sets the task values `trigger` ("true" or "false") and `months` (a JSON list) for the
# MAGIC job's condition task and the training task. With no trigger it appends a `no_trigger` row
# MAGIC to `gold_model_decisions` and ends green; the GPU task is then skipped by the condition.

# COMMAND ----------

for name, default in {
    "code_version": "",
    "wheel": "",
    "wheel_sha256": "",
    "job_run_id": "",
}.items():
    dbutils.widgets.text(name, default)

# COMMAND ----------

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from cdm.promotion import has_new_site_images, trigger_check

WHEEL_SHA = hashlib.sha256(Path(dbutils.widgets.get("wheel")).read_bytes()).hexdigest()
assert dbutils.widgets.get("wheel_sha256") == WHEEL_SHA, f"wheel sha256 {WHEEL_SHA}"
JOB_RUN = dbutils.widgets.get("job_run_id") or "manual"
DECISIONS = "workspace.cdm.gold_model_decisions"

records = [
    json.loads(s) for s in spark.table("workspace.cdm.gold_drift_monthly").toPandas()["summary"]
]
decided: set[int] = set()
for text in spark.table(DECISIONS).toPandas()["record"]:
    months = json.loads(text).get("trigger_months")
    if months:
        decided |= {int(m) for m in months}
result = trigger_check(records, decided=decided, eligible=has_new_site_images)
result |= {"answered_before": sorted(decided), "code_version": dbutils.widgets.get("code_version")}
print(json.dumps(result), flush=True)

# COMMAND ----------

triggered = result["status"] == "trigger"
dbutils.jobs.taskValues.set(key="trigger", value="true" if triggered else "false")
dbutils.jobs.taskValues.set(key="months", value=json.dumps(result.get("months", [])))
if not triggered:
    # The table's own schema, so the row's empty promotion fields stay null, not false.
    row = {
        "decided_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "job_run": JOB_RUN,
        "promoted": None,
        "held_out_gain_points": None,
        "client_val_change_points": None,
        "record": json.dumps(result),
    }
    schema = spark.table(DECISIONS).schema
    spark.createDataFrame([row], schema=schema).write.mode("append").saveAsTable(DECISIONS)
