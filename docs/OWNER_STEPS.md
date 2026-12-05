# Owner steps

This file lists every step only the owner can do: laptop commands, Databricks, GitHub or
Console settings. Each section has a title, why it matters, and the exact commands for
Windows PowerShell. Claude writes the steps and ticks one when the owner says it is done.

There are no secrets in this file. Where a step needs one, the command prompts for it, and
you type or paste it into that prompt only, never into a chat.

Commands assume PowerShell in the repository folder on the laptop (`cd` there first). They
also assume the GitHub CLI (`gh`) and the Databricks CLI (`databricks`) are installed and
logged in, as for earlier deploys.

## Decisions (owner, 2026-12-04)

- The security exception's review date, 2027-03-03, stands.
- Reset the rehearsal job only after #170 is merged; run `move_champion.py --apply` only after
  the challenger's three tasks are SUCCESS and its records are collected; the gold embeddings
  stay dropped; item 7 stays unwired; start the detector-quality workflow once.
- After S15's retries: the cause is serverless auto-optimization; set
  `disable_auto_optimization: true` on every task with a test (#174), and ask before redeploying
  each job, the live monthly job first. S15's evidence is attempt 0 only, shown by file times;
  months 11 to 28 are an unintended retry; no deletes. Items 4 and 5 are not ticked yet. #173
  merges with its three nits fixed (open on 2026-12-04). The detector-quality run is not rerun as is: time a sample,
  estimate, split into parts, and show the estimate before starting. Item 2 keeps waiting for a
  promoted challenger (no rule change). Write the incident up (silent failures, 8D). Ignore
  `mlflow.db` (the owner deletes the local file).
- Showcase: the five items 48 to 52 in `docs/BACKLOG.md`, in order, one PR each; the demo
  recording is back (reversing 2026-12-03). Later: Phase 6, batch-level drift,
  `diagnosis_confirm_type`, and the cohort link as `cohort_count` with three saved definitions
  and no `cohort_propose`. Phase F: reviewed. No other new backlog items without asking.
- Still ask first: every `databricks` command and any script that writes to Databricks, any
  spend, new dependency, delete (S14 included) or change to `.claude/settings.json`.

## Decisions (owner, 2026-12-03)

Given in chat to the laptop session of 2026-12-03, which ran the Databricks CLI and `gh`:

- Approved to run, in order: S16 steps 4 to 8 (the challenger job, started once; on a task
  failure stop and do not rerun), the rehearsal restage from main (S11 step 2) and its job
  file, S15 (count 9), and S17 (the ID export, once).
- Ask first: S14 or any other delete, item 14's 5,000-image run, anything that could cost
  money, any new dependency, any change to `.claude/settings.json`, and anything that needs a
  key or secret (for S3 and S18 the owner types the value into the prompt).
- Ask first, even in auto mode, before any script that writes to Databricks other than through
  the `databricks` CLI, including `scripts/stage_research_job.py`,
  `scripts/deploy_databricks.py` and `scripts/move_champion.py --apply`.
- Security exception: the laptop session uses the owner's personal Databricks admin login until
  item 19's service principals exist (`docs/security-exceptions.md`).
- Backlog: item 8, the Gemini-written report counts; item 13, ONNX dropped, int8 kept for
  after S17; item 7, wire the registry load into the rehearsal before S15 only if it fits in the
  restage (it did not; reasons under item 7); item 2, wait for the S16 result; item 12 dropped;
  item 20 on hold. From PLAN.md: Phase 6, batch-level drift and `diagnosis_confirm_type` stay
  as later; the gold recompute checked and settled; the demo recording and the two open
  questions dropped.
- Check runs with one-off commands, no background watchers; stage files by name; fix or merge
  Dependabot #169.
- Later the same day: reset the rehearsal job (`scripts/deploy_databricks.py`) only after #170
  is merged, so it is reset from the reviewed file, then run S15 once with count 9. Run
  `move_champion.py --tag 1 model_gen v2 --apply` (S16 step 8) only after the challenger run
  ends with all three tasks SUCCESS and its four record files are collected (S16 step 7); on any
  task failure, stop, show the error, do not rerun. The gold embeddings stay dropped; item 7
  stays unwired. Before starting the `detector-quality` workflow, say what it runs, where, and
  whether it costs anything. Add `.claude/settings.local.json` to the repo's `.gitignore`
  (Security Standards 17.4). Still ask before S14 and any other delete.

## Open

### S20. Record the three-minute demo (item 49)

- [ ] Done

**Why it matters:** a hiring manager sees the project work in three minutes, in your
  voice. The script is `docs/demos/walkthrough.md`; it reverses the 2026-12-03 drop (owner,
  2026-12-04).

1. Open Windows PowerShell in the repo folder and get the latest `main`:

   ```powershell
   git switch main
   git pull
   .\.venv\Scripts\Activate.ps1
   ```

2. Run the setup once, before recording (it downloads the champion bundle and builds the
   images; Docker Desktop must be running):

   ```powershell
   python scripts/fetch_champion_bundle.py
   docker compose build
   ```

3. Start the screen recorder (Windows: press `Win+Alt+R` in the Xbox Game Bar, or use any
   recorder you like), follow the six scenes in `docs/demos/walkthrough.md`, and stop near
   three minutes.
4. Watch it once. Check no window shows a secret, an email address or a private tab.
5. Tell Claude where you put it (an unlisted video link or a file outside the repo). Video files
   are not committed.

### S2. Create the watchdog's view-only service principal (item 1; after Thanksgiving)

Waits until after Thanksgiving (owner, 2026-11-16); not needed for item 1 to close.

- [ ] Done

**Why:** Databricks does not email about a scheduled run that never starts, which is what
happened on 1 November. The watchdog (`.github/workflows/drift-watchdog.yml`, 07:17 UTC on the
2nd) asks the Jobs API whether the monthly job ran. It needs its own identity, with **Can View**
on that one job and nothing granted directly beyond it. Like every new identity it also joins
the workspace `users` group and gets whatever that group holds (step 6 checks what that is).
Until it exists, every watchdog run fails as "not configured".

1. In the Databricks workspace, click your user icon (top right), then **Settings**.
2. Go to **Identity and access**. Next to **Service principals**, click **Manage**, then
   **Add service principal**, then **Add new**. Name it `cdm-watchdog` and click **Add**.
3. Open `cdm-watchdog`. On its **Configurations** tab, leave only **Workspace access**
   ticked. The API needs it. Untick anything else, such as Databricks SQL access or cluster
   creation.
4. On its **Secrets** tab, click **Generate secret**. Leave the window open: S3 copies the
   **Client ID** and the **Secret** from it, and the secret is shown only once. Note the
   secret's expiry date: when it expires, the watchdog reports "inconclusive" until a new
   secret is generated and S3 step 3 is repeated.
5. Give it view access to the monthly job only. Go to **Jobs & Pipelines** and open
   `cdm-phase3-monthly-drift` (job 524433148303929). Click **Permissions** (or the **⋮** menu,
   then **Edit permissions**), add `cdm-watchdog` with **Can View**, and click **Save**.
   Don't grant it anything else.

6. Check what the `users` group gives it: open **Catalog**, select the `workspace` catalog,
   then its **Permissions** tab, and look for `users` (or "All workspace users"). Tell Claude
   what it lists; nothing needs changing unless it is more than read access.

If a label differs from these, stop and tell Claude what you see. Don't give the principal any
wider access to work around it.

### S3. Add the three repository secrets for the watchdog (item 1; after Thanksgiving)

Waits until after Thanksgiving (owner, 2026-11-16); not needed for item 1 to close.

- [ ] Done

**Why:** the watchdog reads its credential from GitHub secrets. Only the scheduled or
hand-started watchdog uses them; pushes and pull requests never see them.

Each command prompts for the value. Paste it into the prompt, not into a chat.

1. The workspace URL, as in your browser's address bar up to `.com`, for example
   `https://dbc-1234abcd-5678.cloud.databricks.com`:
   ```powershell
   gh secret set DATABRICKS_HOST --repo erjonb19/clinical-drift-monitor
   ```
2. The **Client ID** from S2, step 4:
   ```powershell
   gh secret set DATABRICKS_CLIENT_ID --repo erjonb19/clinical-drift-monitor
   ```
3. The **Secret** from S2, step 4:
   ```powershell
   gh secret set DATABRICKS_CLIENT_SECRET --repo erjonb19/clinical-drift-monitor
   ```
4. Check that the three names are listed (`gh` never shows the values):
   ```powershell
   gh secret list --repo erjonb19/clinical-drift-monitor
   ```

### S4. Run the watchdog once for November (item 1; after Thanksgiving)

Waits until after Thanksgiving (owner, 2026-11-16); not needed for item 1 to close.

- [ ] Done

**Why:** this proves the credential works before the real check on 2 December. November's
monthly run never started, so the right answer is **missed**. The run should end in failure,
with a line starting `MISSED: job 524433148303929 has no run started by its schedule between
2026-11-01T06:00:00+00:00 and`. A "not configured" or "inconclusive" message means the
credential or its permission is wrong.

1. Start it:
   ```powershell
   gh workflow run drift-watchdog.yml --repo erjonb19/clinical-drift-monitor -f month=2026-11
   ```
2. Wait about ten seconds so the new run exists, then follow it to the end. Pick the newest
   run (the top one) if asked:
   ```powershell
   gh run watch --repo erjonb19/clinical-drift-monitor
   ```
3. Print the watchdog's answer (pick the same run if asked) and tell Claude the line it shows:
   ```powershell
   gh run view --log --repo erjonb19/clinical-drift-monitor | Select-String -Pattern "ok:|MISSED|inconclusive|not configured"
   ```

### S20. Merge the Streamlit app's hashed requirements and check the live demo (item 26)

- [ ] Done

**Why:** item 26 asks that the app installs only from the lock or hashes. The PR replaces
`app/requirements.txt` (`-e .[cohort,demo]`) with hashed pins exported from `uv.lock`; merging
it makes Streamlit Community Cloud reinstall the app, which only you can see. Rolling back is
reverting the PR.

1. Merge the PR "Item 26: the Streamlit app installs only hashed packages from the lock" on
   GitHub (its CI must be green).
2. In Streamlit Community Cloud, open the app's **Manage app** panel and **Reboot app**; watch
   the log until it says the app is running (no `--require-hashes` or `cdm` import error).
3. Open https://cdm-cohort-demo.streamlit.app/ and build one cohort: counts must appear.
4. Tell Claude "S20 done" (or paste the error line from the log). Claude then ticks item 26.
   If it fails, open the merged PR on GitHub and press **Revert**: it opens a revert PR, which
   restores the old `app/requirements.txt` once merged.

### S19. Review the queued incident reports (item 8)

- [ ] Done

**Why:** a report counts as sent only after a person approves it in the review queue (PLAN.md
Phase 4), and item 8 closes only when one alert month has gone through the whole path. The
queue holds `results/phase4/review_queue/month_09_template.json`: replay month 9 (real images
in an order we chose, so **replayed**, not live drift), written by the deterministic template
writer, grounded (every number matches the month's row). After S18 it also holds
`month_09_gemini.json`, the LLM's report for the same month. Work through `docs/runbook.md`
(D3 containment, D6 verification) while you read each one.

1. Read the report and the runbook:
   ```powershell
   git checkout main
   git pull
   Get-Content results\phase4\review_queue\month_09_template.json
   Get-Content docs\runbook.md
   ```
2. Record your decision on a branch (`approved` or `rejected`; the note says what you checked).
   Repeat for `month_09_gemini.json` once it exists:
   ```powershell
   git checkout -b owner/incident-review
   .venv\Scripts\python.exe scripts\incident_report.py review results\phase4\review_queue\month_09_template.json --decision approved --reviewer owner --note "checked the row, abstain share and the hold"
   git add results\phase4\review_queue
   git commit -m "Item 8: owner review of the month 9 incident report"
   git push -u origin owner/incident-review
   ```
3. Tell Claude the branch name; Claude opens the PR and closes item 8 if the Done when is met.

### S18. Set up the Gemini key and run the incident-report eval (item 8)

- [ ] Done

**Why:** the eval (90 calls: 30 staged scenarios, 3 runs each) and the LLM report for month 9
run in `.github/workflows/incident-eval.yml`, by hand only, in a GitHub environment
`llm-eval` that you approve each time. The key lives only in that environment's secret. Free
tier: no charge. The model is `gemini-2.5-flash` (stable on Google's models page; that it is on
the free tier for your key is **not checked**). Free-tier limits change often and may be far
below 91 calls a day: in AI Studio, look up this model's **requests per day** for your key before
step 4, and tell Claude if the model is not on the free tier. Calls are 7 seconds apart for the
per-minute limit. The eval resumes: each run makes at most `max_calls` calls and keeps what it
has, so it can be spread over several days. The prompts hold only staged scenarios and the
committed replay row: no patient data. (The artifact's folders are `eval` and `review_queue`:
the upload drops the common `results/phase4` prefix.)

1. Create a free-tier key at https://aistudio.google.com/apikey (do not paste it anywhere but
   step 3's prompt).
2. Create the environment with you as the required reviewer:
   ```powershell
   $me = gh api user --jq .id
   gh api -X PUT repos/erjonb19/clinical-drift-monitor/environments/llm-eval -F "reviewers[][type]=User" -F "reviewers[][id]=$me"
   ```
3. Add the key as the environment's secret (it prompts for the value; nothing is echoed):
   ```powershell
   gh secret set GEMINI_API_KEY --env llm-eval --repo erjonb19/clinical-drift-monitor
   ```
4. Start the run, then approve it under Actions → the run → **Review deployments**. Set
   `max_calls` to the daily limit minus 1 (the report takes one call); `90` if the limit allows.
   ```powershell
   gh workflow run incident-eval.yml --repo erjonb19/clinical-drift-monitor -f month=9 -f max_calls=90 -f write_report=true
   ```
5. When it ends (every outcome uploads), download the artifact and push it. The last step's
   exit code says what happened: 0 pass, 1 fail, 2 inconclusive, 3 partial (not all 90 runs yet).
   ```powershell
   $Run = gh run list --workflow incident-eval.yml --repo erjonb19/clinical-drift-monitor --limit 1 --json databaseId --jq ".[0].databaseId"
   git checkout main
   git pull
   git checkout -b owner/incident-eval
   gh run download $Run --repo erjonb19/clinical-drift-monitor --dir dist\incident-eval
   New-Item -ItemType Directory -Force results\phase4\eval | Out-Null
   Copy-Item dist\incident-eval\incident-eval-$Run\eval\* results\phase4\eval\
   Copy-Item dist\incident-eval\incident-eval-$Run\review_queue\month_09_gemini.json results\phase4\review_queue\ -ErrorAction SilentlyContinue
   git add results\phase4
   git commit -m "Item 8: Gemini eval run and month 9 report"
   git push -u origin owner/incident-eval
   ```
   Tell Claude the branch name; Claude merges it so the next run resumes from it. If it was
   partial (3), repeat steps 4 and 5 the next day with `-f write_report=false`, until it ends
   with 0, 1 or 2. If a run failed with "Gemini refused the request", the key or the model is
   wrong: tell Claude the HTTP code shown.

### S17. Export the detector-quality image IDs once (item 15)

- [x] Done (2026-12-03, run by Claude from the owner's laptop with the owner's approval:
  statement 01f1ef9b-8fb4-16b9-af71-8dc643553aee, 3,210 val and 3,262 test IDs; #171.)

**Why:** item 15 (time to detect and false alarms, approved 2026-11-09 to run on a GitHub
runner) is built; the champion bundle it scores with is already a release asset (S1). The one
input left is the list of public ISIC image IDs in silver's labelled client validation and test
splits, which only the workspace holds. The file holds public IDs and split names only: no
images, labels or patient data. The runner refuses any file whose counts are not exactly 3,210
validation and 3,262 test IDs.

1. In the Databricks workspace open **SQL Editor**, choose the Serverless Starter Warehouse,
   and run:
   ```sql
   SELECT isic_id, split FROM workspace.cdm.silver_images
   WHERE role = 'client' AND split IN ('val', 'test') AND label IS NOT NULL
   ORDER BY split, isic_id
   ```
   Check the result has 6,472 rows (if it shows 1,000, turn off the editor's row limit and run
   it again). Download it as CSV (the download arrow under the result).
2. Put it in the repo as `config/detector_quality_ids.csv`, check it starts with the header
   row `isic_id,split`, and check the counts. Replace the path with where the download went:
   ```powershell
   git checkout main
   git pull
   git checkout -b owner/detector-quality-ids
   Copy-Item "$HOME\Downloads\export.csv" config\detector_quality_ids.csv
   Get-Content config\detector_quality_ids.csv -TotalCount 2
   Import-Csv config\detector_quality_ids.csv | Group-Object split | Select-Object Name, Count
   ```
   The first line should be `isic_id,split`; the table should show `test` 3262 and `val` 3210.
3. Push it on its own branch and tell Claude the branch name. Claude opens the PR; once it is
   merged, Claude starts the dispatch-only `detector-quality` workflow and commits its results.
   Its run time on the runner is not known yet: the job's limit is 340 minutes, and it
   records its own time in `score_meta.json`.
   ```powershell
   git add config\detector_quality_ids.csv
   git commit -m "Item 15: silver's labelled client val and test IDs (public ISIC IDs only)"
   git push -u origin owner/detector-quality-ids
   ```

### S16. Deploy and run the champion vs challenger GPU job (items 3, 2 and 17)

- [x] Done (2026-12-04, run by Claude from the owner's laptop with the owner's approval: job
  958306547283641, run 166753628676131, all three tasks SUCCESS; the four record files are in
  `results/phase3/challenger/`; v1 tagged `model_gen=v2`.)

Approved by the owner on 2026-11-24 ("the champion vs challenger GPU run on Databricks Free
Edition"). **Why:** item 3 needs one run that scores the champion and a new challenger on the
same images under the committed rule, and items 2 and 17 need the challenger registered as a
second version. The job (`databricks/challenger_job.json`, `cdm-item3-challenger`) has three
tasks: `train_challenger` on one A10 GPU (stops itself at 45 minutes, hard timeout 60), then
`serving_bundle` and `register` on serverless CPU. It never moves the `champion` alias and
writes nothing where the champion's files are. What it does and how it differs from the
2026-10-23 run is in `results/phase3/challenger/spec.json`. Cost: Free Edition charges nothing;
the GPU estimate is under item 3 in `docs/BACKLOG.md`. Expect (an inference, not a result) the
same verdict as 2026-10-23, "not promoted": the data, seeds and recipe are the same.

1. Get the merged code:
   ```powershell
   git checkout main
   git pull
   ```
2. Stage the three notebooks, one wheel and the five input files under this commit. It prints
   a short JSON block with no secrets: send it to Claude. (If `.venv` has no pip, run
   `.venv\Scripts\python.exe -m ensurepip` first. Keep the quotes around the notebook list:
   without them PowerShell splits it at the commas.)
   ```powershell
   .venv\Scripts\python.exe scripts\stage_research_job.py "retrain,serving_bundle,register_model" results/phase3/challenger/spec.json results/phase3/retrain/spec.json results/phase3/serving/results.json results/phase3/serving/spec.json results/phase2/triage/threshold.json
   ```
3. Claude puts those values into `databricks/challenger_job.json` in place of `STAGE_FIRST` and
   merges it. Then get it:
   ```powershell
   git pull
   ```
4. Create the job. Send Claude the job ID it prints.
   ```powershell
   .venv\Scripts\python.exe scripts\deploy_databricks.py --job databricks\challenger_job.json
   ```
5. Start it. Replace `0` with the job ID from step 4:
   ```powershell
   $JobId = 0
   New-Item -ItemType Directory -Force .\dist | Out-Null
   "{""job_id"": $JobId}" | Out-File -Encoding ascii .\dist\challenger_run.json
   databricks jobs run-now --no-wait --json "@dist/challenger_run.json"
   ```
6. When the job's email arrives (success or failure), list the run. Replace `0` with the job ID
   again (a new PowerShell window forgets it):
   ```powershell
   $JobId = 0
   databricks jobs list-runs --job-id $JobId -o json | Out-File -Encoding utf8 .\dist\challenger_runs.json
   Get-Content .\dist\challenger_runs.json | Select-String -Pattern "run_id|life_cycle_state|result_state|start_time|end_time"
   ```
   If a task failed, send Claude the error text from that task's page in the Jobs UI (it holds
   no secrets) and stop here. Do not start it again: once `decision.json` is written, a rerun
   refuses until Claude has looked at what is left on the volume.
7. If it succeeded, copy its four record files into the repo and push them on a branch (public
   numbers and IDs only, no images or weights). Tell Claude the branch name; Claude opens the
   PR, checks the files and updates items 3, 2 and 17.
   ```powershell
   git checkout -b owner/challenger-results
   $R = "dbfs:/Volumes/workspace/cdm/raw/results/phase3/challenger"
   databricks fs cp "$R/decision.json" results\phase3\challenger\decision.json
   databricks fs cp "$R/challenger_models.json" results\phase3\challenger\challenger_models.json
   New-Item -ItemType Directory -Force results\phase3\challenger\serving, results\phase3\challenger\registry | Out-Null
   databricks fs cp "$R/serving/results.json" results\phase3\challenger\serving\results.json
   databricks fs cp "$R/registry/lineage.json" results\phase3\challenger\registry\lineage.json
   git add results\phase3\challenger
   git commit -m "Item 3: the challenger run's records"
   git push -u origin owner/challenger-results
   ```
8. Tag registry v1 with its model generation (item 2; `docs/rollback.md` step 2), so both
   versions carry `model_gen`:
   ```powershell
   .venv\Scripts\python.exe scripts\move_champion.py --tag 1 model_gen v2 --apply
   ```

### S15. Run the rehearsal job once by hand through months 2 to 10 (items 4 and 5; before S14)

- [x] Done (2026-12-04, run by Claude from the owner's laptop with the owner's approval: run
  231655495601542; attempt 0's evidence in `results/phase3/rehearsal/run_s15.json`. Serverless
  auto-optimization retried it twice, writing months 11 to 28 to the rehearsal tables (silent
  failure #17). **Still for the owner:** say whether the failure email arrived, and its subject
  line.)

**Why:** items 4 and 5 need a live alert: a broken target and a drift alarm that reach you, not
only a flag in a table. The rehearsal's own tables now hold month 1, so one manual run with
`count` = 9 replays months 2 to 10 there. In the committed record of the 23 October replay
(`results/phase3/monthly/slo_replay.json`), months 7 and 8 raised a skin-type II drift alert;
months 9 and 10 (all Buenos Aires, then all PAD-UFES-20) also tripped the overall drift alarm and
broke the abstain-share target (0.20 and 0.28 against 0.15); and month 10 also broke the delayed
balanced accuracy target. If that repeats, the run saves every month, then fails with
"ALERT (not a job error)" naming months 7 to 10, and the job's failure email reaches you. These are real images from
real hospitals, not staged drift, written only to the rehearsal tables and folder. It runs on
serverless CPU (Free Edition), like the 23 October replay of 12 months.

2026-12-03: the rehearsal's notebook and wheel were restaged from main (a6900f8), and the job is
reset from `databricks/monthly_drift_rehearsal_job.json` before step 1, so this run also runs the
input contract (item 18) on each month and records its counts in each month's row (month 1, from
20 November, ran without it):
```powershell
git checkout main
git pull
.venv\Scripts\python.exe scripts\deploy_databricks.py --job databricks\monthly_drift_rehearsal_job.json
```

1. Start it, overriding only `count`:
   ```powershell
   New-Item -ItemType Directory -Force .\dist | Out-Null
   '{"job_id": 746196917078725, "notebook_params": {"count": "9"}}' | Out-File -Encoding ascii .\dist\rehearsal_run9.json
   databricks jobs run-now --no-wait --json "@dist/rehearsal_run9.json"
   ```
   `--no-wait` returns at once with the run ID. The run itself takes a while: it scores 9
   months of 300 images (the validation baseline is already saved from 20 November).
2. When it ends, it should end in failure with an "ALERT (not a job error)" message, and the
   failure email should arrive. Then collect:
   ```powershell
   databricks jobs list-runs --job-id 746196917078725 -o json | Out-File -Encoding utf8 .\dist\rehearsal_runs.json
   Get-Content .\dist\rehearsal_runs.json | Select-String -Pattern "run_id|trigger|life_cycle_state|result_state|state_message|start_time"
   databricks fs cp -r --overwrite dbfs:/Volumes/workspace/cdm/raw/results/rehearsal/monthly .\dist\rehearsal
   ```
3. Send Claude: the run's lines from step 2 (with its `state_message`; if that is short or
   generic, copy the error text from the run's page in the workspace, under Jobs & Pipelines),
   whether the email arrived and its subject line, and the contents of `month_09.json`, `month_10.json`,
   `slo_09.json` and `slo_10.json`. Then do S14.

### S14. Delete the rehearsal job (item 1)

- [ ] Done

**Why:** after S15, the rehearsal (job 746196917078725) has done its work, and its evidence
is committed in `results/phase3/rehearsal/`. Its cron, `0 0 6 20 11 ?`, fires every 20 November, so it should not
stay in the workspace. Do this after S15, once its evidence is committed.

```powershell
databricks jobs delete 746196917078725
$me = (databricks current-user me -o json | ConvertFrom-Json).userName
databricks workspace delete "/Users/$me/cdm/rehearsal_monthly_drift"
```

Dropping its three tables is your call; they are separate from the real ones. In a SQL editor:

```sql
DROP TABLE IF EXISTS workspace.cdm.rehearsal_drift_monthly;
DROP TABLE IF EXISTS workspace.cdm.rehearsal_prediction_audit;
DROP TABLE IF EXISTS workspace.cdm.rehearsal_drift_baseline;
```

## Done

Ticked steps move here with the date.

### S13. Approve the flag-first deny rules for curl and `gh api` (item 23)

- [x] Done (owner merged #150; 2026-11-24: Claude re-ran the flag-first `curl -X POST` check against a local port and it was refused; item 23 ticked; step 2's `/permissions` list was not reported, and the owner asked for the tick on the POST refusal).

2026-11-20: approved by the owner in chat (step 1). The PR that adds the rules is open for the
owner to merge; step 2 follows the merge.

**Why:** in a cloud session on 2026-11-19, `curl -X POST <url>` (flag right after `curl`) was
not denied. Every curl and `gh api` write rule in `.claude/settings.json` needs some text
between the command and the flag. Item 23 can't close until a POST is denied in that form too.
Changing permission settings needs your approval, and this session was refused when it tried.

1. Reply in chat with: "Approved: add the flag-first curl and gh api deny rules to
   .claude/settings.json." Claude then opens a PR with the rules listed under item 23 in
   `docs/BACKLOG.md` and a test, and stops: you merge it.
2. After the merge, start a new cloud session and check `/permissions` lists the new rules.
   Tell Claude what it shows, and whether `curl -X POST` is now refused (Claude re-runs that
   check against a local port, so nothing is sent anywhere).

### S12. Collect the rehearsal's evidence (item 1; 20 November, after 06:30 UTC)

- [x] Done (owner, 2026-11-20: list-runs, month_01.json and slo_01.json sent; committed in `results/phase3/rehearsal/`). Step 4, deleting the rehearsal job, is S14.

**Why:** Claude commits the evidence as a rehearsal: the run's trigger (it must say
`PERIODIC`), its result and its month file.

The rehearsal job's ID is 746196917078725 (S11 step 4, 2026-11-18).

1. The run, with its trigger and result:
   ```powershell
   New-Item -ItemType Directory -Force .\dist | Out-Null
   databricks jobs list-runs --job-id 746196917078725 -o json | Out-File -Encoding utf8 .\dist\rehearsal_runs.json
   Get-Content .\dist\rehearsal_runs.json | Select-String -Pattern "run_id|trigger|life_cycle_state|result_state|start_time"
   ```
2. Its files:
   ```powershell
   databricks fs cp -r dbfs:/Volumes/workspace/cdm/raw/results/rehearsal/monthly .\dist\rehearsal
   Get-ChildItem .\dist\rehearsal
   ```
   Send Claude the lines from step 1 and the contents of `month_01.json` and `slo_01.json`.
3. Only if S2 to S4 are done (they wait until after Thanksgiving; item 1 does not need this),
   run the watchdog against the rehearsal job. It should end **ok**:
   ```powershell
   gh workflow run drift-watchdog.yml --repo erjonb19/clinical-drift-monitor -f month=2026-11 -f job_id=746196917078725
   gh run watch --repo erjonb19/clinical-drift-monitor
   gh run view --log --repo erjonb19/clinical-drift-monitor | Select-String -Pattern "ok:|MISSED|inconclusive|not configured"
   ```
   Pick the same run (the top one) if asked. Send Claude the line it prints.
4. Afterwards, delete the rehearsal job and its notebook copy. Dropping its three tables is
   your call; they are separate from the real ones.
   ```powershell
   databricks jobs delete 746196917078725
   $me = (databricks current-user me -o json | ConvertFrom-Json).userName
   databricks workspace delete "/Users/$me/cdm/rehearsal_monthly_drift"
   ```
   ```sql
   DROP TABLE IF EXISTS workspace.cdm.rehearsal_drift_monthly;
   DROP TABLE IF EXISTS workspace.cdm.rehearsal_prediction_audit;
   DROP TABLE IF EXISTS workspace.cdm.rehearsal_drift_baseline;
   ```

### S10. Confirm the security alerts are closed (#123, #124)

- [x] Done (2026-11-19: GitHub lists Dependabot alerts #6 to #10 as fixed at 04:50 UTC after #144, none dismissed; #1 to #5 and code scanning #3 closed per the owner, 2026-11-18)

2026-11-18 (owner): Dependabot alerts #1 to #5 and code scanning alert #3 are closed, with no
open code scanning or secret scanning alert. Five new Dependabot alerts opened in `uv.lock`:
#10 (uv, Critical) and #6, #7 and #8 (cryptography, High) and #9 (cryptography, Moderate). PR #144 fixes them through the lockfile; this
step is ticked once GitHub shows #6 to #10 closed.

**Why:** Claude cannot read the alert lists: the API returns 403 without admin access.

1. On GitHub: **Security**, **Dependabot**. Alerts #1 to #5 (transformers) should be closed
   by #123.
2. **Security**, **Code scanning**. Alert #3 (`app/api/main.py`) should be closed by #124's
   next CodeQL run.
3. Tell Claude which, if any, are still open.

### S11. Deploy the scheduled rehearsal of the monthly job (item 1; by 18 November)

- [x] Done (owner, 2026-11-18: job `cdm-rehearsal-monthly-drift` = 746196917078725; the deploy script printed "schedule ok: 0 0 6 20 11 ? UTC UNPAUSED")

**Why:** the deadline (26 November) comes before the real monthly run on 1 December. The
rehearsal is a temporary copy of the monthly job (`databricks/monthly_drift_rehearsal_job.json`),
scheduled for **06:00 UTC on 20 November** (the cron repeats each 20 November, so S12 deletes
the job afterwards). It runs the monthly notebook as of the merged commit, with the same bundle. The real job still
runs an older copy (staged at 44451c6); the current one also has the targets and alert path
(items 4 and 5), the rehearsal switch, and a fix that keeps later months' labels out of a
month's targets, so this is also the first Databricks run of that code. It replays month 1
into its own tables
(`workspace.cdm.rehearsal_drift_monthly`, `rehearsal_prediction_audit` and
`rehearsal_drift_baseline`) and its own folder
(`/Volumes/workspace/cdm/raw/results/rehearsal/monthly`). It never writes the real `gold_*`
tables, the real results folder, or the real job's notebook: it is imported under another name.
Its results are labelled a rehearsal everywhere. It shows that a fresh scheduled copy of the
job fires and runs end to end; it cannot show why the real job missed 1 November (S6 looks
for that). The real 1 December run is still checked by the watchdog on 2 December.

If it can't be deployed by 19 November, tell Claude, who will move the date.

1. Get the merged code:
   ```powershell
   git checkout main
   git pull
   ```
2. Stage the notebook, the wheel and the three input files under this commit. It prints a short
   JSON block with no secrets: send it to Claude. The script builds the wheel with pip; if your
   `.venv` was made with `uv sync` it has no pip, so run
   `.venv\Scripts\python.exe -m ensurepip` first.
   ```powershell
   .venv\Scripts\python.exe scripts\stage_research_job.py --workspace-name rehearsal_monthly_drift monthly_drift results/phase3/monthly/spec.json results/phase3/serving/results.json config/slo.json
   ```
3. Claude puts those values into the rehearsal job file in place of `STAGE_FIRST` and merges it.
   Then get it:
   ```powershell
   git pull
   ```
4. Create the job. The script reads the job back and stops if the schedule is paused or
   different. Send Claude the job ID it prints.
   ```powershell
   .venv\Scripts\python.exe scripts\deploy_databricks.py --job databricks\monthly_drift_rehearsal_job.json
   ```
5. If S2 is done: give `cdm-watchdog` **Can View** on `cdm-rehearsal-monthly-drift` too, the
   same way as S2 step 5.

### S9. Check `.claude/settings.json` is loaded (item 23)

- [x] Done (owner, 2026-11-18: `/permissions` in a fresh laptop session lists the deny rules; what it showed is under item 23 in `docs/BACKLOG.md`)

**Why:** the deny rules from #97 only count once a new Claude Code session reads them.

1. Start a new Claude Code session on this repository and run `/permissions`.
2. Check the deny list includes `Bash(rm -rf *)`, the `.env` read rules and the `find -delete`
   and `find -exec` rules. Tell Claude what it shows.

### S6. Find why the monthly job did not run on 1 November (item 1)

- [x] Done (owner, 2026-11-18: schedule, runs and audit history collected; the finding is under item 1 in `docs/BACKLOG.md`)

**Why:** the probe showed the Free Edition scheduler does fire this kind of schedule, so the
cause lies with the monthly job itself (job 524433148303929).

1. Its schedule and pause state now. Check `quartz_cron_expression` is `0 0 6 1 * ?`,
   `timezone_id` is `UTC` and `pause_status` is `UNPAUSED`:
   ```powershell
   New-Item -ItemType Directory -Force .\dist | Out-Null
   databricks jobs get 524433148303929 -o json | Out-File -Encoding utf8 .\dist\monthly_job.json
   Get-Content .\dist\monthly_job.json | Select-String -Pattern "quartz|timezone|pause_status|creator|run_as|created_time"
   ```
2. Every run the job has had, including skipped or failed attempts:
   ```powershell
   databricks jobs list-runs --job-id 524433148303929 -o json | Out-File -Encoding utf8 .\dist\monthly_runs.json
   Get-Content .\dist\monthly_runs.json | Select-String -Pattern "run_id|trigger|life_cycle_state|result_state|start_time"
   ```
3. Its change history since 20 October, in a SQL editor in the workspace. This includes any
   deploy (`reset`, `update`, `create`) and any event by another identity:
   ```sql
   SELECT event_time, action_name, user_identity.email AS who, response.status_code,
          request_params['job_id'] AS job_id
   FROM system.access.audit
   WHERE service_name = 'jobs'
     AND event_date >= '2026-10-20'
     AND (request_params['job_id'] = '524433148303929'
          OR action_name IN ('create', 'delete'))
   ORDER BY event_time;
   ```
   If the query says the table does not exist or you lack access, skip it and say so;
   your earlier queries of 2026-11-06 used it, so it should work.
4. Send Claude the matching lines from 1 and 2 and the rows from 3. Remove anything you consider
   private, such as email addresses, first.

### S1. Upload the champion bundle as a release asset (items 6, 13, 15, 21; by 18 November)

- [x] Done (owner, 2026-11-18: uploaded to v1.0.0, 65 MB; manifest SHA-256 and `Service.load` checked; licence note in the release notes under "Model weights")

**Why:** the champion smoke test (item 6), the champion benchmark (13), detector quality (15)
and the `docker compose up` demo (21) all need the evaluated model in CI. CI downloads it from a
GitHub release and checks its SHA-256 before use. Today every one of them skips or waits.

**Which bundle:** registry version 1, alias `champion`. Its serving bundle is the Databricks
folder `/Volumes/workspace/cdm/raw/deploy/serving/d7191f4`, the one `databricks/monthly_drift_job.json`
and `docs/rollback.md` name.

**Which release:** attach it to the existing release `v1.0.0` (published 2026-10-23), so no
new tag is needed.

**Licence:** you approved public weights on 2026-10-23, for non-commercial research use with
attribution, because the training images include CC-BY-NC ones. The release asset is public.

1. Download the bundle folder from the volume:
   ```powershell
   databricks fs cp -r dbfs:/Volumes/workspace/cdm/raw/deploy/serving/d7191f4 .\dist\champion\d7191f4
   ```
2. Check it is the evaluated bundle: its manifest's SHA-256 must be
   `5734add1790eadd6f2e36d767bd78d6fcf5a791484756ed616edf721e8eedee5`
   (`bundle.manifest_sha256` in `results/phase3/serving/results.json`):
   ```powershell
   (Get-FileHash .\dist\champion\d7191f4\manifest.json -Algorithm SHA256).Hash.ToLower()
   ```
   Then check it with the repository's own loader, which needs the laptop's `.venv` with torch
   and `cdm` installed. It checks every file's SHA-256 and each seed's weights hash, and must
   print `ok`:
   ```powershell
   .venv\Scripts\python.exe -c "from pathlib import Path; from cdm.serving import Service; Service.load(Path('dist/champion/d7191f4')); print('ok')"
   ```
3. Pack it into one archive (`tar` is built into Windows 10 and 11):
   ```powershell
   tar -czf .\dist\cdm-champion-bundle-d7191f4.tar.gz -C .\dist\champion d7191f4
   ```
4. Check its size, which must be under 2 GB (GitHub's limit per asset):
   ```powershell
   "{0:N0} MB" -f ((Get-Item .\dist\cdm-champion-bundle-d7191f4.tar.gz).Length / 1MB)
   ```
5. Upload it to the `v1.0.0` release:
   ```powershell
   gh release upload v1.0.0 .\dist\cdm-champion-bundle-d7191f4.tar.gz --repo erjonb19/clinical-drift-monitor
   ```
   Then add the terms to the release notes. Open the release page
   (`gh release view v1.0.0 --web --repo erjonb19/clinical-drift-monitor`), click **Edit**, and
   add a line such as: "cdm-champion-bundle-d7191f4.tar.gz: model weights trained on ISIC
   images including CC-BY-NC ones. Non-commercial research use only, with attribution to the
   ISIC Archive and the image contributors. Not for clinical use."
6. Get its SHA-256 in lower case:
   ```powershell
   (Get-FileHash .\dist\cdm-champion-bundle-d7191f4.tar.gz -Algorithm SHA256).Hash.ToLower()
   ```
7. Send Claude two lines: the SHA-256 from step 6, and this URL:
   `https://github.com/erjonb19/clinical-drift-monitor/releases/download/v1.0.0/cdm-champion-bundle-d7191f4.tar.gz`.
   Claude fills `bundle_asset` in `config/champion_smoke.json`, and CI then runs the smoke test.

`dist/` is ignored by git, so nothing here gets committed.

### S5. Delete the scheduler probe job (item 1)

- [x] Done (owner, 2026-11-18: job 325029901767432 deleted and confirmed gone)

**Why:** the probe (job 325029901767432) did its work, and its results will be committed in
`results/phase3/scheduler_probe/runs.json` by #127. Its schedule (`0 0 6 8,9,10 * ?`) fires on
the 8th, 9th and 10th of every month, so it runs again on 8 December unless it is deleted. Do
this once #127 is merged, and before 8 December.

```powershell
databricks jobs delete 325029901767432
```

The four probe files in `/Volumes/workspace/cdm/raw/results/scheduler_probe/` can stay; they
are small. The probe's job definition and notebook stay in `databricks/` as the record of the code
that produced `results/phase3/scheduler_probe/runs.json`.

### S7. Add `gitleaks` to the required checks on `main` (item 25)

- [x] Done (owner, 2026-11-14)

**Why:** the secret scan runs on every push, but merging does not wait for it unless it is a
required check.

1. On GitHub, open the repository, then **Settings**, **Branches** (or **Rules**,
   **Rulesets**), and edit the rule for `main`.
2. Under **Require status checks to pass**, add `gitleaks`. Keep `quality`, `image`,
   `analyze (actions)` and `analyze (python)`.
3. Click **Save changes**.

### S8. Make the default workflow token read-only (item 28)

- [x] Done (owner, 2026-11-14)

**Why:** every workflow already asks for `contents: read`, but the repository default decides
what a new workflow gets if it forgets.

1. On GitHub: **Settings**, **Actions**, **General**, **Workflow permissions**.
2. Choose **Read repository contents and packages permissions**, and click **Save**.
