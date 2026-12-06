# Spec: an automated retraining pipeline (backlog item 17)

Written by Claude on 2026-11-09; the separate `promote_challenger` job was approved by the
owner the same day. Nothing is built or run. Any GPU run
needs the owner's approval of its estimate first.

## Today

The retraining loop ran once by hand (2026-10-23, `databricks/notebooks/retrain.py`, run
624636213399909): the challenger was not promoted, and its weights were not kept. The champion
check (silent-failures #12) and the decision rule (`results/phase3/retrain/spec.json`) exist.
Item 3 decided that every challenger is registered, whether or not it is promoted, with a
`model_gen` tag.

## The pipeline: one Lakeflow job, five tasks

1. **trigger_check** (CPU): reads `gold_drift_monthly`. It continues only when a month is in
   alert **and** that month's labels have arrived (its delayed accuracy is recorded), so the
   challenger can train on labelled new-site images. Otherwise it ends the run green with the
   status `no_trigger`, written to `gold_model_decisions`.
2. **train_challenger** (GPU, one A10 task, the deadline from `retrain.py`): fine-tunes a
   challenger per champion seed, as `retrain.py` does today, after the champion check passes.
   **A change from today:** it always saves the challenger's checkpoints to the volume (today
   they are saved only on promotion), so every challenger can be registered.
3. **evaluate** (GPU or CPU): scores champion and challenger on the same held-out images
   (patient-disjoint new-site images and client validation) and applies the pre-committed rule
   (`results/phase3/retrain/spec.json`: gain of at least 2.0 points, paired lower bound above
   0, client validation change of at least -1.0 point), plus the model targets of item 4
   (`config/slo.json`, built 2026-11-09) on the held-out set.
4. **decide** (CPU): writes `decision.json` and a row in `gold_model_decisions` with
   `promoted_by_rule` true or false.
5. **register** (CPU): always registers the challenger in Unity Catalog with `model_gen`, the
   SHA-256 of the decision file just written and the run ID as tags, then ends the run. It
   never moves the `champion` alias.

**Change to item 17's wording (approved by the owner, 2026-11-09; BACKLOG item 17 is updated):**
the item asked for one job that "stops for a human approval". This spec uses a separate job, `promote_challenger`, run by
hand by the owner, because this repo knows of no approval step inside a Lakeflow job on Free
Edition (not checked against the docs). The human approval is the act of running it with two
inputs:
the registry version to promote and the decision file's SHA-256. It refuses unless that
decision says `promoted_by_rule: true` and its hash matches; then it moves `champion`, rebuilds
the serving bundle, and writes the old and new versions to `gold_model_decisions`, so the
rollback in item 2 can move the alias back.

## Done when (from BACKLOG item 17)

The job definition is committed and tested; one approved run goes from trigger to a registered
version and a decision file; the alias moves only after the owner runs `promote_challenger`.

## Changes made while building the promotion half (2026-11-09; approved by the owner, 2026-11-10)

Found when `promote_challenger` was built (`cdm.promotion`); nothing has run:

1. **The decision key is `promoted`**, the key `retrain.py` already writes
   (`results/phase3/retrain/decision.json`), not `promoted_by_rule` as written above. The
   future `decide` task should keep writing `promoted`; if it wrote `promoted_by_rule`, every
   promotion would be refused (safe, but it would need this check changed).
2. **The serving bundle is built and checked before registration, not by `promote_challenger`.**
   The registration step tags the version with `decision_sha256` and
   `serving_bundle_sha256`; `promote_challenger` refuses a version without both, so the alias
   can never point at a version whose bundle was not checked. After the move it records the
   `check_registered_model` run as pending, as the rollback steps do (`docs/rollback.md`).
3. **The trigger on the committed replay is months 7 to 11**, not "9 to 12" as written below:
   months 7 and 8 alerted on skin type II, 9 to 12 on the overall test, and month 12's labels
   arrive only after the replay. (Superseded 2026-12-05: the job's trigger also requires
   Buenos Aires images, as `retrain.py` does, so only months 7 to 9 count; see "Built
   2026-12-05" below.)

## Tests before any run

- `trigger_check` logic on committed month records (the replay's months 9 to 12 would trigger
  only once their labels are recorded).
- The promote job refuses a wrong hash, a rule-rejected decision and a missing version.
- The job file: one GPU task with a deadline, no retries, `max_concurrent_runs` 1, unpaused
  only if the owner wants it on a schedule (otherwise triggered by the monthly job's alert).

## Cost (estimate, not a result)

The 2026-10-23 run used one A10 task under a 45-minute deadline (60-minute hard timeout);
at about 0.065 GPU DBU a minute that is about 3 to 4 GPU DBUs a run, before start-up time and
any GPU time for the evaluate task. **(ask)** before any.

## Open for the owner

- Should a scheduled monthly job start the pipeline on its own, or only the owner?
- Which challenger data: the new site's labelled images only, or those plus the clients'
  training images (today's choice)?

## Built 2026-12-05 (code, not run)

The training job is `databricks/retraining_job.json` (`cdm-item17-retraining`, no schedule):

1. **trigger_check** (CPU, `databricks/notebooks/retraining_trigger.py`): reads every month
   record in `gold_drift_monthly` and the months earlier retrainings answered (`trigger_months`
   in `gold_model_decisions` records), applies `cdm.promotion.trigger_check`, and sets the task
   values `trigger` and `months`. With no trigger it appends a `no_trigger` row (promotion fields
   null) and the run ends green.
2. **triggered** (a condition task): `trigger == "true"`; otherwise the GPU task and everything
   after it are skipped, so no GPU starts.
3. **train_challenger** (one A10, 45-minute deadline, 60-minute timeout): `retrain.py` with
   `trigger_months` from the trigger task (each must also pass the notebook's own check: an
   alert in a month with Buenos Aires images), checkpoints always kept, and item 4's targets
   (`config/slo.json`) reported for both models on the held-out set beside the rule
   (`cdm.promotion.held_out_targets`; the abstain share is not measured there, as the task fits
   no OOD detector). The rule itself is unchanged. `next_step` now says the challenger is
   registered next and that only `promote_challenger` moves the alias.
4. **serving_bundle** and 5. **register**: as in item 3's challenger job, alias left empty,
   `model_gen` v3.

Every output path carries `{{job.run_id}}`, so a second run never meets the first's
`decision.json`. Months an earlier retraining answered never trigger again
(`trigger_check(..., decided=...)`): without that, a scheduled job would retrain every month on
the replay's old alerts. Tests: `tests/test_promotion.py`, `tests/test_retraining_job.py`.

**What a run would do today (read from committed files, not from the workspace):** the job's
trigger counts only alert months with Buenos Aires images, the training task's own condition
(`cdm.promotion.has_new_site_images`; months 10 and 11 alerted but are PAD-UFES months, which
`retrain.py` refuses; month 12 too, whose labels never arrived). In the replay those are months 7 to 9, and the two earlier retrainings
answered all three (`results/phase3/retrain/decision.json`, `results/phase3/challenger/decision.json`).
So a run today ends at `trigger_check` with `no_trigger`, the GPU task skipped by the condition.
No new labelled Buenos Aires month arrives after the replay, so the "one approved run from
trigger to registered version" needs a new triggering month that does not exist; that is the
owner's call (for example, a run against months not yet answered on rehearsal tables, which this
job does not support, or accepting the trigger-check-only run as the evidence it can give).

Other limits: the held-out set has 301 Buenos Aires images, probably under 100 melanomas, so the
melanoma referral target will likely read `insufficient_data` there; the referral threshold is
the champion's validation threshold (`v2-ensemble-final-seeds0-1-2`), applied unchanged to the
challenger; a failed training task writes no decision row, so its months trigger again on the
next run (harmless while runs are by hand). The condition task carries no retry settings (the
Jobs API says condition tasks do not support retries); `tests/test_job_retries.py` leaves
condition tasks out for that reason.

**Not built:** the monthly job starting this job on an alert (the spec's open question 1 is
still the owner's), and the staging values (`STAGE_FIRST`, filled by
`scripts/stage_research_job.py retraining_trigger,retrain,serving_bundle,register_model
results/phase3/challenger/spec.json results/phase3/retrain/spec.json
results/phase3/serving/results.json results/phase3/serving/spec.json
results/phase2/triage/threshold.json config/slo.json`, the files item 3's job staged plus
`config/slo.json`; `retrain.py` refuses to start without the last two in `files_sha256`).
