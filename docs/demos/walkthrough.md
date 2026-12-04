# Demo walkthrough: three minutes

The current demo script (2026-12-04); it replaces [`docs/walkthrough.md`](../walkthrough.md).

A screen recording for a hiring manager. Every command runs on `main` from the repo folder in
Windows PowerShell with the project's `.venv` active. **Before recording**, run the two setup
commands once so nothing downloads on camera:

```powershell
python scripts/fetch_champion_bundle.py
docker compose build
```

Say the words in quotes in your own voice; they are a guide, not a script to read. Every number
on screen comes from a committed file named on screen. A research prototype, **not for clinical
use**: say so once, in scene 1.

## Scene 1 (0:00 to 0:25): the problem

**Show:** the README on GitHub, top of the page (the diagram and the three numbers).

"A skin-lesion model that is accurate at the hospitals it learned from gets worse at a new
hospital, and nobody finds out until the diagnoses come back. This project watches each month's
images for that shift before any label arrives. It is a research prototype on public images,
not for clinical use."

## Scene 2 (0:25 to 1:05): it catches a new hospital

**Run:**

```powershell
docker compose up --abort-on-container-exit --exit-code-from demo
```

**Show:** the demo's last lines (the drift test result and each batch's abstain share).

"Two containers: the model's API, and a client that sends it 50 images from the hospitals it
knows and 50 smartphone photos from a hospital it never saw. The drift test compares the two
sets of scores. It trips, and the model says 'I am not sure' on a share of the new photos
instead of guessing. Fifty images is a demonstration, not a measurement."

## Scene 3 (1:05 to 1:40): the monthly job and the alert

**Show:** `results/phase3/rehearsal/run_s15.json` on GitHub (the `alert_message` line), then
`docs/ALERT_GUIDE.md`.

"On Databricks a job runs every month: it checks each image is usable, scores them, tests for
drift, and checks the model's targets. When something breaks, the run fails on purpose with a
message that starts 'ALERT', and Databricks emails it. This page tells the person who gets that
email what it means and what to do, in plain words."

## Scene 4 (1:40 to 2:10): a person stays in charge

**Run:**

```powershell
python -m json.tool results/phase4/review_queue/month_09_template.json
```

**Show:** the `groundedness` block (19 numbers, none unmatched) and `"status": "pending_review"`.

"After an alert, a report is drafted. Every number in it is checked against the month's data,
and it waits in a queue until a person approves it. Retraining works the same way: a new model
replaces the current one only if it wins under a rule written before the run, and here it did
not: plus six points at the new hospital, but it lost too much at the old ones."

## Scene 5 (2:10 to 2:40): mistakes are written down

**Show:** `docs/incidents/2026-12-04-serverless-retries.md`, the timeline table.

**Run:**

```powershell
python -m pytest -q tests/test_job_retries.py tests/test_splits.py
```

"This month a Databricks retry ran my rehearsal past the months I asked for. I wrote it up as an
incident, fixed the job settings, and added a test that fails if any job can retry again. The
other test checks that no patient's lesion is in both training and test data."

## Scene 6 (2:40 to 3:00): what is not done

**Show:** `docs/BUILT_VS_PLANNED.md`.

"This file is the line between built and planned. The API is not deployed, the detector's
false-alarm rate has not been measured yet, and staged drift is always labelled staged. It runs on free tiers;
the only paid spend so far is under three cents of Claude Haiku."
