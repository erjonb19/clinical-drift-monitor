# Built vs planned

What is built, what is scaffolded, and what has not been started. This file is the
reference for what may be claimed about the project: nothing is listed as built until it
runs and is reproducible from the repository.

**This is a personal portfolio project.** No patients, clinicians or business decisions
depend on it.

Last updated: 2026-11-25.

## Built

Working, tested, and run on real data. Results in `results/phase0/`.

### Phase 0: fix the science (done, signed off 2026-09-29)

- HAM10000 download from Harvard Dataverse with MD5 checks and metadata validation;
  PathMNIST (224 px) and CIFAR-10 as fixed 2,000-image OOD subsets (`src/cdm/data.py`).
- Lesion-level 70/15/15 split, stratified by diagnosis: 5,229 / 1,120 / 1,121 lesions.
  Tested for leakage on synthetic data in CI and on the real metadata locally.
- EfficientNet-B0 fine-tuning with class-weighted loss, best epoch chosen on validation
  balanced accuracy (`src/cdm/train.py`). Best weights saved beside the data.
- Three OOD detectors, all fit on training data only and scored the same way for every
  set: Mahalanobis (nearest class mean, PCA 256), max softmax probability, energy
  (`src/cdm/ood.py`). AUROC, FPR@95TPR, mean and range over seeds (`src/cdm/eval.py`).
- One command (`python -m cdm.reproduce`) that saves each seed as it finishes, resumes
  from saved seeds, and refuses an AUROC below 50% or uncommitted code.
- Deterministic CPU training from code `0427b47`: seeded before the model is built, fixed
  thread count, PyTorch deterministic algorithms, seeded data workers. Tested in CI and
  checked once on real data.
- **Measured:** balanced accuracy 78.0% (76.4–79.3) over 3 seeds on CPU. OOD results
  and their caveats in the README.

Known limits, documented rather than fixed:
- The reported seeds came from code that seeded after building the model, so their
  ranges understate run-to-run variation; the measured rerun spread is reported next to
  them ([silent-failures #6](silent-failures.md)). Not rerun, by decision.
- Mahalanobis on CIFAR-10 is unstable and sensitive to PCA size
  ([phase0-note.md](phase0-note.md)).

### Phase 1: data engineering (built 2026-09-29)

Run on Databricks Free Edition; evidence in `results/phase1/run_evidence.json`, explained in
[phase1-note.md](phase1-note.md).

- Ingest job task (`src/cdm/ingest.py`): lands 22,657 images (HAM10000 10,015 from ISIC
  collection 212; Barcelona 5,000, capped and pinned; Buenos Aires 1,616; MSK 3,728;
  PAD-UFES-20 2,298) with a manifest and SHA-256 per file. Reruns download nothing already
  landed and reuse stored hashes.
- Declarative pipeline (`pipelines/lakehouse.py`): Auto Loader bronze, silver with Phase 0's
  split reproduced exactly (`cc2b196cd5bf58ad`), a quarantine table, and 11 gates that fail
  the update. All 11 passed on real data.
- Gold job task (`src/cdm/gold.py`): embeddings (model version `imagenet-effb0`), per-image
  scores, the val/test baseline, and per-site and per-skin-type statistics.
- Broken-input demo: a small faulted copy fails the update on `gate_results`, once (no
  retries), with exactly the six expected gates failing.
- Deployment by CLI (`scripts/deploy_databricks.py`, `databricks/*.json`) and the runbook.

Known limits:
- Auto Loader's incremental pickup of new files: exercised on 2026-10-04 by the v2 data
  update (job run 708528812450324). bronze_images grew by exactly the 4,999 new Barcelona
  files (22,657 to 27,656), confirmed by the update's flow metrics; every gate passed,
  including frozen_splits_kept. Evidence: `results/phase2/v2/data_checks.json`.
- Databricks reports only the first failing gate; the rest are confirmed by running
  `cdm.gates.run_all` on silver, as the note describes.
- Gold embeddings use pretrained ImageNet features; Phase 2 recomputes them.

### Phase 2: ML (built 2026-09-29 to 2026-10-06)

Run on Databricks serverless GPU (1x A10G) and serverless CPU; training runs in MLflow
(experiment `cdm-phase2`). Every committed result is also an MLflow run in `cdm-evidence`
(`results/mlflow_runs.json`; Phase 0 to 2 files were logged after the fact on 2026-10-20 and are
tagged so). Record: [phase2-note.md](phase2-note.md).

- Silver splits for Barcelona and MSK by lesion, with HAM10000's Phase 0 split pinned and v1
  lesions frozen in v2 (`config/splits_v1.csv`, gate `frozen_splits_kept`).
- v2 data: Barcelona to 9,999 images. Auto Loader picked up only the new files.
- Tuning ladder on validation only: no rung beat the control (`results/phase2/ladder/`).
- 3 centralized and 6 federated models (Flower FedAvg and FedProx, clients trained in sequence in
  one process). One test look per model (`results/phase2/v2/test/final_test.json`). The
  federated models were trained with `flwr` 1.39.0. On 2026-11-19 the lockfile moved to 1.43.0
  for security fixes in its cryptography and uv dependencies (#144); the federated results were
  not re-run, and a re-run would use 1.43.0.
- Drift table: 4 detectors × 3 setups × 2 real held-out sites + 2 benchmark sets
  (`results/phase2/drift/v2/`). Mahalanobis was shipped by the pre-set rule.
- Triage operating point, committed before test (`results/phase2/triage/`).
- Label provenance, the Buenos Aires local recalibration, and the analysis look (seven-class
  external accuracy, results by skin type, worst misses; `results/phase2/analysis_look/`).
- Patient-level split check, run on silver (`results/phase2/patient_overlap/`, silent-failures #9).
  The `patients_in_one_split` gate is part of `gate_results`, which fails a pipeline update on
  any violation. It first ran in research Phase A's updates (`61686b98`, `5992b755`), and both
  completed. Its row from those updates is not committed.

Known limits:
- Splits are by lesion. 47 MSK patients span splits, and HAM10000 and Barcelona cannot be
  checked. The measured test effect is small.
- Detector scores do not reproduce between GPU and CPU, so batch-level drift and the gold
  recompute moved to Phase 3.
- Error analysis is partly done: the confusion matrices by site and skin type and the review
  worksheet are research Phase D.
- Registering the model in Unity Catalog moved to Phase 3 (done there: v1, alias champion).

### Item 3: champion vs challenger (run 2026-12-04)

- `databricks/challenger_job.json` (job 958306547283641, run 166753628676131; all three tasks
  SUCCESS): one A10 task trains the challenger and keeps its weights, a CPU task builds and
  checks its serving bundle, and a CPU task registers it with its decision tags without moving
  the `champion` alias. Spec committed before the run (`results/phase3/challenger/spec.json`).
  Result: not promoted (+6.23 points held out, -1.59 on client validation against a -1.0
  limit; `results/phase3/challenger/decision.json`); registered as v2, `decision=rejected`.
  Items 2 (rollback drill) and 17 (start by a drift alert) stay open: see `docs/BACKLOG.md`.

### Backlog item 18: input contract (built 2026-11-09; first Databricks run 2026-12-04)

- `cdm.contract`: enforced checks (format, resolution, aspect ratio, near-duplicates) quarantine
  with a reason; blur and exposure only flag (uncalibrated). In the API (422, a `quarantined`
  count, `input_flags`) and in the monthly notebook (quarantined images are not scored; counts go
  in the month's row; a spike alerts). Run on Databricks in the rehearsal (S15, run
  231655495601542): months 2 to 10 quarantined 1 to 9 of 300 images each, all near-duplicates,
  no spike (`results/phase3/rehearsal/month_02.json` to `month_10.json`).

### Backlog item 15: detector quality on staged shifts (run 2026-12-20)

- `scripts/detector_quality.py` and `detector-quality.yml` score staged (synthetic) blur,
  brightness, JPEG and age-mix shifts with the shipped bundle on a GitHub runner and simulate
  200 12-month sequences per cell under the monthly job's rule. Spec committed first (#75); run
  50573124682 on code 11c0f9e; results in `results/phase3/detector_quality/results.json`, the
  table in the README. Staged only: no real drift is in these numbers.

### Research Phase A: OMOP tables (built 2026-10-21)

- `config/omop_concepts.csv`: 107 source values mapped to 67 OMOP concepts, each checked
  against two Athena downloads (`scripts/omop_concepts.py`). 15 values have no verified
  concept (0, with reasons), including modality: no DICOM vocabulary was offered.
- `cdm.omop`: person, observation_period, condition_occurrence, procedure_occurrence,
  image_occurrence, cdm_source and concept, plus seven gates. The pipeline publishes them as
  `workspace.cdm.omop_*`, with `omop_gate_results` (fails the update) and `omop_profile`.
  The first build (update `61686b98`, code `cf10fee`) passed every gate. It was rebuilt
  with Gender concepts (update `5992b755`, code `0239a19`), which also passed every gate.
- `docs/data_dictionary.md` is generated from the column definitions and the build, and a
  test keeps it current.
- Unity Catalog lineage from bronze through silver into every OMOP table, read from
  `system.access.table_lineage` the next day (the table lags):
  `results/research/a_omop/lineage.json`. A test checks every OMOP table has a silver edge.
- Not built: the `observation` table listed in PLAN.md. Every mapped field has a home in
  another table, so it would be empty.

### Research Phase B: BiomedCLIP baseline (built 2026-10-22)

- `cdm.vlm` (pinned BiomedCLIP, zero-shot, drift metrics, paired bootstrap) and `cdm.probe`
  (3-seed linear probe), tested in CI with a fake model, including that drift scores point
  the right way.
- One Databricks serverless GPU job embedded every image (`databricks/vlm_job.json`, run
  1040483728228282, 186 seconds of embedding); embeddings in `workspace.cdm.gold_vlm_embeddings`.
- `scripts/vlm_baseline.py`: `select` on train and validation wrote the committed spec; one
  test look ran as a serverless CPU job (`databricks/vlm_look_job.json`, run
  930314930675108) after a dry run on validation. The lock is written only after the
  results are saved. Results and spec are logged to MLflow; numbers in the README.
- The look's trail: a first attempt on the laptop was stopped by Claude Code for low system
  memory before it wrote its started lock (that code wrote the lock before scoring any test
  image, and no lock file was left), so no metric was computed or seen. Then dry runs on
  validation on the laptop and on Databricks (`results/research/b_vlm/dry_run/`), the
  preflight (`vlm_baseline.py preflight --code-version f4cf563`) passed, and the job ran once
  with `mode=look`. Its wheel (`deploy/f4cf563/cdm-0.1.0-py3-none-any.whl`) had sha256
  `47e1bc6fe2f3ebdc2c5c7b782f16b75f306cd6bdfa459a114c0aee43ba1e4afa` when uploaded; the job
  did not check it (later jobs do).

### Research Phase C: subgroups (built 2026-10-22)

- `cdm.subgroups` (age bands, concept-ID groups, intervals within groups, drift by group, the
  reproduction gate), tested in CI; `databricks/notebooks/subgroups.py` and
  `databricks/subgroups_job.json` (serverless CPU, wheel and inputs hash-checked), staged by
  `scripts/stage_research_job.py`.
- First run (570257730256860) under `spec.json`; after a fresh review, `spec_v2.json` added the
  MSK-overlap row, zero-shot, Fitzpatrick type, site and alert rates by group, and an
  alignment gate for saved drift scores. Second run 534810524836120 (a first v2 attempt failed
  at its first query, before any metric). Both results files and specs are logged to MLflow.
- Known limits: the first run's `results.json` carries intervals for some withheld metrics
  (v2 does not); the notebook in the workspace is imported from the staged commit but its
  source hash is recorded by the staging script, not checked inside the job.

### Research Phase D: Grad-CAM review worksheet (built 2026-10-22)

- `cdm.explain` (Grad-CAM, the weight-randomization check) and `cdm.review` (selection,
  confusion tables), tested in CI; `databricks/notebooks/review_worksheet.py` and its job,
  one run (624234357242388) under the committed spec, with a reproduction gate on the shipped
  checkpoint. Results logged to MLflow.
- The worksheet exists (MLflow artifact, `gold_review_worksheet`, overlays in the volume).
  **Not reviewed:** `reviewer_notes` is blank until a person fills it in.

### Research Phase E: image plus metadata (built 2026-10-22)

- `cdm.fusion` (metadata encoding fit on train, five variants), tested in CI;
  `databricks/notebooks/fusion.py` and its job: selection on validation (run
  230673257459446) committed as the spec, then one test look (run 75228269324996) with an
  attempt log, results saved before the lock. Spec and results logged to MLflow.
- Known limit: the ImageNet-feature variants chose the grid's lowest learning rate; the
  grid was not widened.
- Follow-up (owner's option b): the shipped model's own features, extracted on GPU
  (`databricks/shipped_features_job.json`, run 498023462798649), scored as a new variant
  pair with `cdm.fusion.select_per_seed` and its own spec and single look
  (`databricks/fusion_shipped_job.json`, mode=look committed; run 124072636853443).

### Research Phase G: research informatics services (2026-10-21 and 22; G1 to G4 checked against their Done when on 2026-11-25)

- G1: `docs/EVAL_PLAN.md`, `docs/governance.md`, the request issue form and the project board.
- G2: the governed cohort service and phenotype library, with tests; run on the workspace OMOP
  tables for seven synthetic requests (#8 to #14). Stand-in decisions are in
  `results/research/g2_cohort/synthetic_approvals.jsonl`; `phenotypes/approvals.jsonl` holds
  the project owner's own decisions, recorded by the owner on 2026-10-23: five v2 phenotypes
  approved and `melanoma_dermoscopy` v2 rejected (its request is commercial, which the CC-BY-NC images do not allow). The v1 files stay undecided.
- G3: dataset metadata, `CITATION.cff` and the quickstart notebook, run in CI offline. The
  Zenodo release v1.0.0 was made on 2026-10-23 with the owner's approval (DOI
  10.5281/zenodo.23600426; concept DOI 10.5281/zenodo.23600425 for all versions).
- G4: `scripts/service_metrics.py` and `docs/service_metrics.md`, with tests; request numbers
  come from a committed snapshot of the issue tracker.

### Research Phase G5: clinical text extraction (built and scored 2026-10-23)

- `cdm.extract` and `scripts/extraction.py`: note sources (MTSamples; MIMIC-IV-Note behind a
  tier 2 switch, never sent to an outside API), label choices from the concept map, the Haiku
  extractor with a spend log and budget cap, a keyword baseline, the labelling sheet, scoring
  and error categories. Tested with made-up notes and a recorded transport.
- Scored 2026-10-23 on 67 MTSamples scoring notes (8 dev notes used first, prompt unchanged):
  Haiku 77.6% diagnosis, 76.1% body site, 92.5% confirmation, against the keyword baseline's
  50.7%, 17.9% and 62.7% (`results/research/g5_extraction/score.json`, logged to MLflow). The
  labels were pre-annotated by Claude and human-reviewed (`label_provenance.json`), so the LLM's
  agreement may be inflated by shared judgements. $0.0265 of Haiku spend in total.
- Not done: the per-error label review in `errors.csv`, and a second human labeller.

### Research Phase G6: public cohort demo (live since 2026-10-22)

- `app/cohort_demo.py` and `cdm.demo`: the cohort service on public PAD-UFES-20 metadata,
  fetched at start-up; each visitor approves in a scratch file. Its logic is tested in CI on a
  made-up stand-in, and the page ran once locally against live ISIC metadata (Streamlit's
  test harness). Deployed on Streamlit Community Cloud on 2026-10-22, with the owner's approval:
  https://cdm-cohort-demo.streamlit.app/. The live page was opened once: it loaded the live metadata, and Run refused an
  unapproved definition and logged the refusal.

### Tooling

- `scripts/log_evidence.py`: committed results file to MLflow run, refusing uncommitted files.
  CI checks every indexed file still matches its logged hash.

### Phase 3: per-run cost tracking (partly built 2026-10-22)

- `scripts/cost_table.py` builds `workspace.cdm.gold_job_costs` from `system.billing.usage`,
  `system.billing.list_prices` (USD) and `system.lakeflow`: DBUs, GPU or CPU from an
  explicit SKU list, list-price equivalent, wall time and result, per job run and per
  pipeline update. Checks fail the build if the price join drops or duplicates usage rows,
  a row has no price, or a SKU is unknown.
- `results/phase3/costs/result_costs.json` traces each committed results file that names a
  job run to that run's cost. Refreshed 2026-10-23 (billing to 2026-10-22 23:00 UTC): 13 of 31
  traced (12 job runs, 5.4 DBUs, $2.08 at list price); the other 18 ran after the billing
  cutoff. The whole table (all job runs and pipeline updates billed so far): 34.3 GPU and 26.7
  CPU DBUs, $31.62 at list price. Free Edition charges nothing. Not scheduled; refreshed by hand.

### Phase 3: serving bundle, risk-coverage and the API (built 2026-10-23; not deployed)

- `cdm.serving` (NumPy Mahalanobis scorer, risk-coverage, the prediction service) and
  `databricks/notebooks/serving_bundle.py`: one CPU run (682399318227929) under the committed
  spec built the bundle in the volume, chose the abstain threshold on validation and made one
  look at test and the new hospitals.
- `app/api/` (FastAPI) and `Dockerfile`: tested in CI and run locally in Docker
  (`scripts/api_local_check.py`, `results/phase3/serving/api_local_checks.json`). Not
  deployed: the free public deploy is blocked. On 2026-10-23, with the owner logged in and public
  weights approved, Hugging Face returned 402 Payment Required for both a Docker and a Gradio Space ("hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription"); no Space was created. Render's free tier is too tight on memory, and
  the owner chose not to pay. `scripts/deploy_space.py` stays (it refuses a bundle other than
  the evaluated one).
- Known gap: the bundle job wrote its attempt log after computing test features (the spec
  said before); stated in the README.

### Phase 3: the monthly drift job (built 2026-10-23)

- `cdm.monitor` (replay schedule, PSI and KS alert rule, per-skin-type alerts, delayed
  accuracy; tested) and `databricks/notebooks/monthly_drift.py`, scheduled monthly. The
  12-month replay ran as one backfill (830837634650904); `gold_drift_monthly`,
  `gold_prediction_audit` and `gold_drift_baseline` exist. The first scheduled run was due on
  1 November 2026; its outcome is not yet recorded in this repository.

### Phase 3: Unity Catalog model and lineage (partly built 2026-10-23)

- `databricks/notebooks/register_model.py` (run 505700557738191) registered the evaluated serving
  bundle as `workspace.cdm.skin_lesion_classifier` v1 (alias `champion`, bundle hash as a tag), with
  the clients' training split of `silver_images` logged as its input, and read 31 lineage edges from
  `system.access.table_lineage` (`results/phase3/lineage/lineage.json`).
- A second job loaded `models:/workspace.cdm.skin_lesion_classifier@champion` through the registry and
  matched the bundle's answers on made-up images (`results/phase3/lineage/registered_model_check.json`).
  Correction: that file says "fresh environment (pip requirements from the model)"; the load ran in the
  job's own environment, which has the cdm wheel installed, so the model's packaged code and pins were
  not tested in isolation.
- Lineage into the audit and drift tables (built 2026-10-23): a one-off job (run
  355850019183618) rewrote `gold_prediction_audit`, `gold_drift_baseline` and `gold_drift_monthly`
  through Spark joins, with every row checked unchanged and a restore on any failed check
  (`results/phase3/lineage/spark_writes.json`). `system.access.table_lineage` now has edges from
  `silver_images` into the audit and baseline tables and from both into the monthly table
  (`spark_writes_edges.json`). `gold_drift_monthly` gained two count columns, `audit_rows` and
  `baseline_rows`. The first attempt failed on a check bug and was retried once by Databricks;
  both attempts restored the tables, and their edges remain in the system table
  (`spark_writes_attempts.json`).
- The monthly job's writes now go through the same joins (staged at 44451c6). They have not run:
  the first run with this code was the scheduled one due on 1 November, not yet recorded here.
- Gap: the monthly job does not load the model through its registry URI, so no edge runs from
  the registered model to the audit table; no lineage screenshot.

### Phase 3: retraining loop and CI accuracy gate (built 2026-10-23)

- `databricks/notebooks/retrain.py` and `databricks/retrain_job.json` (one A10 task, 45-minute
  deadline, no retries): it refuses to run without an alert month containing Buenos Aires images,
  fine-tunes a challenger per champion seed, compares it on patient-disjoint Buenos Aires images
  and client validation, and applies the rule in `results/phase3/retrain/spec.json`. One run
  (624636213399909): not promoted (+6.2 points at Buenos Aires, -1.6 on client validation
  against a -1.0 limit); the decision is also appended to `workspace.cdm.gold_model_decisions`.
  The first attempt (348183905966601) never started (GPU start-up timed out; no code ran).
- If promoted, the notebook saves the challenger checkpoints to the volume (written, never
  run). The bundle rebuild and the registry move are not built.
- Champion check (2026-11-03, silent-failures #12; written and tested, not yet run on
  Databricks): `cdm.champion` and the notebook score the champion before any training, record
  the models file's SHA-256 and weight hashes in the decision, and refuse a champion validation
  score more than 0.75 points (two images of the smallest validation class) from the committed
  one, with a refusal record. `databricks/retrain_job.json` must be regenerated before a rerun.
- `tests/test_eval_gate.py` with `config/eval_gate.json`: floors on the committed serving
  metrics and on any promoted challenger, with a self-test that a regression fails.

### Security hardening (security audit items, 2026-11-11)

Built and checked by tests in CI; what each item does is in `docs/BACKLOG.md` (items 23 to 47).
- Supply chain: every action pinned to a commit; the API image's base pinned by digest, with
  Debian security updates and no setuptools; Trivy fails on fixable HIGH and CRITICAL;
  Dependabot with a 7-day cooldown; gitleaks over the full history with a planted-key self-test;
  read-only workflow tokens; ruff's security rules.
- Code: uploads decoded only by JPEG and PNG, refused above 50 megapixels from the header;
  `torch.load(weights_only=True)` everywhere; the serving bundle's manifest must hash every
  checkpoint and detector; CIFAR-10 files checksummed before unpickling; spreadsheet formulas
  neutralised in the G5 CSVs; the $5 Haiku cap fails closed without its spend log.
- API (`app/api`, not deployed): security headers, no public schema, response models, refusal
  events logged without an address or body.
- Public cohort demo (item 47): DuckDB external access off and locked, no error details in the
  browser, per-session temporary folders and a definition cap, the ISIC client held to its own
  host with byte caps. Redeployed by the owner's reboot on 2026-11-13; the live page was not
  checked from the cloud session.
- Workflow audit: zizmor, pinned by hash, on every workflow change (item 37, 2026-11-11).
- Scheduled drift job (item 1, 2026-11-20): a rehearsal copy of the monthly job started by its
  schedule and finished green, writing its own tables and files (`results/phase3/rehearsal/`).
  The real monthly job's first scheduled run (1 November) did not start, and its cause is not
  found; its 1 December run is still to come.
- Champion smoke test in CI (item 6, 2026-11-18): the release-asset bundle, SHA-256 checked,
  scores 50 public test-split images on every push.
- `docker compose up` demo (item 21, 2026-11-18): with the champion bundle it tripped the drift
  alarm on 50 PAD-UFES-20 photos against 50 test-split images (a demonstration on small
  batches; `results/phase3/compose_demo/champion_2026-11-18.json`).
- Locked installs: CI installs only from `uv.lock` (7-day `exclude-newer`; uv pinned by
  version and checksum), and the API image installs only hashed packages exported from it
  (items 26 and 27, 2026-11-13).
- Serving benchmark (item 13, 2026-11-25): the dispatch-only load test of the champion on a
  GitHub runner, with CPU measured per level; the bottleneck is CPU compute
  (`results/phase3/serving/benchmark_champion_cpu.json`). Not done: ONNX (failed parity) and
  int8 quantization.
- Claude Code permission rules (item 23, 2026-11-24): `.claude/settings.json` is committed; in a
  cloud session a flag-first `curl -X POST` and a push to `main` were refused, consistent with its
  deny rules (the refusal names no rule); that session's `/permissions` list was not reported. Known gaps are listed under item 23.
- The Streamlit app's hashed requirements (the rest of item 26, 2026-11-25): installed and run
  from hashes in a test venv; not yet confirmed on the live demo, which merging redeploys (S20).

## Scaffolded

### Phase 3: ONNX export (tried 2026-10-22; parity failed)

- `cdm.serve_onnx` exports each shipped seed with features and logits and a dynamic batch,
  measures parity and latency, and applies the noise-based rule; tested in CI on a toy
  model. `databricks/notebooks/onnx_export.py` measured PyTorch's own batch-size noise
  (run 540132085766008) and then ran the parity check once under the amended spec
  (run 885785618939922): **failed**, ONNX gaps 3 to 7x PyTorch's noise and top-class changes
  on stable images. The root cause is unknown (both the noise and the gap are far above
  usual float32 differences). The ONNX files are in the volume; nothing serves them.

### Research Phase F: prep (2026-10-22)

- F: `docs/cohort_contract.md`, a draft waiting for the owner's review.

### Tooling

- CI: ruff, ruff format, mypy (strict) and pytest on every push, an accuracy gate on the
  committed metrics (`tests/test_eval_gate.py`), and a Docker build and smoke test with an
  untrained test bundle.

### Backlog item 1: scoring after replay month 12 (2026-11-09)

- `cdm.post_replay` and `results/phase3/monthly/post_replay_spec.json`: label-free signals (OOD
  score, embedding drift on the baseline's top 5 components, predicted-class mix, top softmax
  probability), a 100-image minimum and an explicit `scored` / `no_new_data` / `failed` status.
  Tested on synthetic data only; not wired into the monthly notebook; nothing scored with it.

### Backlog items 4 and 5: model targets and alerts (2026-11-09)

- `cdm.slo`, `config/slo.json`, `scripts/slo_report.py`: three targets (melanoma referral
  sensitivity over a pooled window with a Wilson interval, delayed balanced accuracy, abstain
  share) and the alert path (a failed run with an "ALERT" message, which Databricks emails).
  Wired into `databricks/notebooks/monthly_drift.py`. First raised on Databricks in the rehearsal
  (S15, 2026-12-04, `results/phase3/rehearsal/run_s15.json`); the real monthly job has sent none.
  Checked on the committed replay months, and on Databricks in the rehearsal's months 2 to 10
  (S15, 2026-12-04), which judged melanoma referral sensitivity from live referral counts: met in
  months 4 to 8, broken in 9 and 10. Targets accepted by the owner (2026-11-09), provisional until
  the backfill below has run.
- `cdm.backfill`, `databricks/notebooks/melanoma_backfill.py` and its job: the melanoma
  referral count of replay months 1 to 12, rebuilt from the audit table and checked against the
  committed months. Written and tested on synthetic data; not run (the owner runs it with the
  redeploy), so the replay months' melanoma target still reads "insufficient data".

### Phase 4: eval scenarios (2026-11-03)

- `cdm.scenarios` and `scripts/phase4_scenarios.py`: 30 synthetic (staged) drift scenarios in
  `results/phase4/scenarios.json`, each a month record shaped like `gold_drift_monthly`'s summary,
  built from seeded made-up scores run through the monitoring code's own drift tests; known
  findings derived from each record and a fixed rules context (the job's rules and the finding
  words, committed with the scenarios). `results/phase4/eval_spec.json` sets the scoring and the pass
  threshold (Claude's proposal, approved by the owner 2026-11-24).
- `cdm.groundedness` (2026-11-24): the groundedness check, with its rounding and percent rules;
  tested on hand-written text and the committed scenario records only. No generator or LLM call
  exists yet, so no report has been checked.
- `cdm.report_eval` (2026-11-24): scores recorded runs under the approved spec (correctness,
  the groundedness gate, 2 of 3 runs, outages apart, pass / inconclusive / fail). Tested on
  made-up runs only.
- Incident reports (item 8, 2026-11-25): `cdm.incident`, `scripts/incident_report.py`, the
  review queue, `docs/runbook.md` and the dispatch-only `incident-eval` workflow. One report is
  queued (replay month 9, replayed, by the deterministic template writer, grounded), not yet
  reviewed. The Gemini client is tested with a fake server only: no LLM has been called, so no
  LLM report or eval result exists.

## Not started

- Phase 3's remaining items: CPU batch drift and the diagnosis_confirm_type ingest.
- Phase 4's runs: the Gemini eval and an LLM-written report (built, not run; owner steps S18
  and S19). Phase 5 is built except the optional demo recording.
- Closed without being built (owner, 2026-11-03): the Gram backup detector (dropped: a CPU
  refit missed the GPU fit's normalizer by up to 11.8% in Phase 2) and the GPU-fit serving-setup
  check (superseded: the served bundle fits its detector on CPU features). See PLAN.md's
  decisions log.
- Phase 6 (CMS readmission drift) is deferred (owner decision, 2026-10-23): the only CMS table
  is a single 748-row snapshot with no monthly history. See the PLAN decisions log.
- The course notebook in `reference/` is history,
  not a starting point; its numbers are superseded by Phase 0.
