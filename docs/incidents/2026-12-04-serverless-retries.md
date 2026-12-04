# Incident 2026-12-04: serverless retries ran the rehearsal past its months (8D)

A platform incident, not drift: no model, image or patient data is involved. Real images in a
chosen order (replayed) were scored, on the rehearsal's own tables only. Silent failure #17.

## D1. Team

The owner (decisions, Databricks approvals). Claude (ran the commands from the owner's laptop
with the owner's approval, investigated, wrote this report). Independent review by a separate
agent on each PR.

## D2. Problem

- **What:** the rehearsal of the monthly drift job (job 746196917078725) ran its task three
  times in one run (231655495601542) though the job file set `max_retries: 0`.
- **Asked for:** months 2 to 10 once (`count` 9, owner step S15).
- **Got:** months 2 to 10 (attempt 0, as designed, ending in "ALERT (not a job error)"), then
  months 11 to 19 (attempt 1) and 20 to 28 (attempt 2), each ending in an ALERT failure.
- **Where it wrote:** `workspace.cdm.rehearsal_drift_monthly`, `rehearsal_prediction_audit` and
  `/Volumes/workspace/cdm/raw/results/rehearsal/monthly` only. The real `gold_*` tables, the real
  results folder and the real job were not touched (`tables=rehearsal`).
- **Not known:** how many failure emails the owner received (one per attempt is likely; not
  reported yet).

## Timeline (UTC, 2026-12-04)

| Time | Event | Source |
| --- | --- | --- |
| 05:12:08 | #170 merged (the rehearsal restaged from a6900f8) | `gh pr view 170` |
| before 05:14 | The rehearsal job reset from the merged file (`deploy_databricks.py`, owner's OK) | session log |
| 05:14:16 | Run 231655495601542 starts, attempt 0 | `jobs get-run` |
| 05:18:29 to 05:24:42 | Months 2 to 10 saved | `databricks fs ls -l` |
| 05:24:45 | Attempt 0 fails: ALERT for months 8 to 10 | `jobs get-run-output` |
| 05:24:49 to 05:28:29 | Attempt 1 (not asked for): months 11 to 19, ALERT | same |
| 05:28:31 to 05:33:50 | Attempt 2 (not asked for): months 20 to 28, ALERT; the run ends `FAILED` | same |
| later on 2026-12-04 | Claude sees three task entries in `jobs get-run`, stops all Databricks work and reports to the owner | session |
| 2026-12-04 | The owner confirms the cause (serverless auto-optimization) and the fix | chat |
| 14:16:22 | #174 merged: `disable_auto_optimization: true` on every task, with a test | `gh pr view 174` |

## D3. Containment

- Stopped: no rerun, no further Databricks writes until the owner's OK.
- Nothing deleted (the owner's rule; S14 and any delete wait for the owner).
- Evidence limited to attempt 0: the 18 month and SLO files for months 2 to 10 were last modified
  inside attempt 0's window (05:14:16 to 05:24:45), so attempts 1 and 2 did not change them
  (`results/phase3/rehearsal/run_s15.json`). Months 11 to 28 are recorded as an unintended retry
  and are not used.
- The live monthly job (524433148303929) checked: its two runs each had one attempt, so the
  real tables were not affected (`results/phase3/monthly/live_job_attempts_2026-12-04.json`,
  transcribed from the CLI).

## D4. Root cause

1. **Serverless auto-optimization retries failed tasks by default**, on top of the job's retry
   policy; `max_retries: 0` does not turn it off. The setting is the task's
   `disable_auto_optimization: true` (Databricks:
   [Configure and edit tasks](https://docs.databricks.com/aws/en/jobs/configure-task), retry
   policy). None of the repo's 29 job files set it.
2. **The monthly notebook is not idempotent per run.** It starts at the month after the last one
   in its table (`START`, `databricks/notebooks/monthly_drift.py`) and runs `count` months. A
   retry of the same run therefore continues instead of repeating the same months, so each retry
   advanced the replay. An idempotent job would have rewritten months 2 to 10 three times.
3. **Why it was not seen before:** the alert path fails the run on purpose, and this was its
   first live failure of notebook code on serverless; the 20 November rehearsal and the real
   job's runs all succeeded. One earlier sign was missed: on 2026-10-23 the retraining job's
   run 348183905966601 tried to start its compute twice in one run
   (`results/phase3/retrain/attempts.json`; no notebook code ran), which may have been the same
   automatic retry; it was not recognised as such then.

## D5. Permanent fix

- **Built (#174):** `disable_auto_optimization: true` on all 35 tasks in all 29
  `databricks/*job*.json`.
- **Not built (proposed, needs the owner's OK):** an idempotency guard in the monthly notebook:
  before scoring, refuse to continue if a month in its table was already written by this same
  job run (`job_run` is already recorded in each row), so a retry of a run that saved months
  fails at once instead of advancing.

## D6. Verification

- `tests/test_job_retries.py` fails if any task lacks the setting (passes on `main`).
- **Pending:** each live job carries the setting only after it is redeployed
  (`scripts/deploy_databricks.py --job ...`, the owner's OK each time, the monthly job first);
  then `databricks jobs get <id>` must show `disable_auto_optimization: true` on every task.
- **Pending:** the next intended failure (an ALERT) must show one attempt in `jobs get-run`.

## D7. Prevention

- The test above runs in CI on every push.
- `docs/silent-failures.md` #17 records the pattern: a platform default that overrides a
  setting that looks sufficient, and a job that is not idempotent per run.
- When checking any Databricks run, read `jobs get-run`'s task list (attempt numbers), not only
  the run's final state.

## D8. Close

Open until D6's pending checks pass. Items 4 and 5 stay unticked (owner, 2026-12-04).
