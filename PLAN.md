# Clinical Imaging Drift Monitor Plan

Sep 27, 2026 · Erjon Brucaj

Turn the ECE 570 notebook into a deployed system that flags when a skin lesion classifier sees data it was not trained for. Fix the science first, then add the data, model, serving and LLM layers in phases 0 to 5 (Phase 6 is Later, owner, 2026-12-05), about seven weeks of evenings, at zero cost.

## Where it stands

*This section describes the course notebook as it stood when the plan was written (September 2026); it is kept as history. What is built now is in [docs/BUILT_VS_PLANNED.md](docs/BUILT_VS_PLANNED.md), and the order of work since 2026-11-06 is [docs/BACKLOG.md](docs/BACKLOG.md).*

The notebook proves you can fine-tune a model in PyTorch and score drift detectors with the right metrics. Its numbers are not yet defensible, so Phase 0 comes before anything else.

| Piece | Today | What an interviewer would say |
| --- | --- | --- |
| Classifier | EfficientNet-B0 fine-tuned on 10% of HAM10000, 3 epochs, CPU | No held-out accuracy reported, so nobody knows if it learned anything |
| Mahalanobis, HAM vs CIFAR-10 | AUROC 4.1% | Below 50% means the score points the wrong way. In-distribution samples were scored against their true class, CIFAR against the nearest class, and in-distribution scoring used training data |
| Mahalanobis, HAM vs PathMNIST | AUROC 43.4% | PathMNIST ran through the ImageNet model, not the fine-tuned one, and PCA was refit on PathMNIST, so the two sides live in different spaces |
| Federated, FEMNIST | FedAvg 71.9%, Gram 81.3% AUROC | Client models reached 5 to 12% accuracy, and weights were averaged once, not over rounds |
| Federated, HAM | AUROC 62% | Each client held one class, so every client scored 100% and learned nothing useful |
| Code | One notebook, TensorFlow and PyTorch mixed | Not runnable end to end, no tests, no seeds beyond a few |

The strongest honest result today is the FEMNIST comparison: Gram matrix scoring beat Mahalanobis after FedAvg. Everything else gets rerun.

## Target system

The end state is a small production-shaped system: a lakehouse feeds training, the model is served behind an API that returns a drift score with every prediction, and a monthly job writes a grounded incident report when a new site's data drifts.

Flow:

1. Source images (HAM10000 + ISIC archive)
2. Lakehouse (Databricks, bronze to gold, with gates)
3. Training (PyTorch, Flower federated learning, MLflow)
4. Registry + ONNX (versioned model, fast CPU inference)
5. Scoring API (label, OOD score, abstain flag)
6. Monthly drift job (new batches vs baseline)
7. LLM incident report (grounded in drift metrics)
8. Dashboard + runbook (Streamlit, one-command demo)

ISIC does not reliably record the contributing institution (`attribution` is often "Anonymous"), but each image belongs to collections, and several collections come from one hospital. A **site** is therefore a named set of collections in `config/sites.json`. Sites become the federated clients, and held-out sites play the new hospital.

## Data and drift sources

Real drift is the headline. Staged drift exists only to score the detector against a known answer, and the README labels it as staged.

| Source | Real or staged | What it shows |
| --- | --- | --- |
| ISIC Archive, replayed by site month by month | Real data, chosen order | Shifts that already exist: other hospitals, clinical photos vs dermoscopy, more skin types than HAM10000 |
| ISIC Archive, new images checked monthly | Real and live | Whatever contributors add. Months with nothing new are logged as no new data |
| Built-in shifts on known dates (blur, brightness, age mix) | Staged | Time to detect and false alarm rate, because the start date is known |

The ISIC Archive is public in AWS S3 with no account needed, grows when contributors add data, and carries license, attribution, collections, age, sex, body site, image type and, for about 2% of images, Fitzpatrick skin type per image ([AWS registry](https://registry.opendata.aws/isic-archive/), [example image](https://api.isic-archive.com/images/ISIC_6589782/)). How often new images arrive is not published.

## Stack

Databricks Free Edition is the center, lined up with the Data Engineer Associate and ML Associate certifications. Everything stays free.

| Layer | Tool |
| --- | --- |
| Storage and ingest | Unity Catalog volumes and Delta tables, Auto Loader for new images |
| Bronze to gold | Lakeflow Declarative Pipeline in PySpark, with expectations as the data quality gates |
| Scheduling | Lakeflow Jobs (monthly drift run) |
| Training | PyTorch on Databricks serverless GPU (1x A10G, confirmed 2026-09-30), Colab Pro as backup |
| Tracking and registry | MLflow, model registered in Unity Catalog |
| Federated learning | Flower |
| Serving | PyTorch on CPU behind FastAPI in Docker, public on a free tier (Render, or Hugging Face Spaces if Render's memory cannot fit PyTorch; blocked 2026-10-23: Hugging Face now needs a paid plan, Render is too tight); ONNX was attempted and failed parity |
| LLM reports | Gemini free tier, run from committed drift rows in a manual GitHub workflow (not inside the Databricks job), groundedness check from the governed agent |
| UI | Streamlit Community Cloud, calling the API |
| Tests and CI | pytest and GitHub Actions |

Source: [Databricks Free Edition limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations).

## Phase 0: Fix the science (about 1 week)

Every later phase builds on these numbers, so they have to survive a skeptical reviewer first.

- [x] Split train, validation and test by lesion, not by image. HAM10000 has several images of the same lesion, so a random split leaks.
- [x] Train on the full dataset locally on CPU (an overnight run), 10 to 15 epochs, class-weighted loss. Report balanced accuracy and per-class recall on the test split.
- [x] Fit PCA and Mahalanobis statistics on training features only. Score held-out in-distribution images and every OOD set the same way, against the nearest class mean.
- [x] Run every OOD set through the same fine-tuned model and the same PCA.
- [x] Add two standard baselines: maximum softmax probability and energy score.
- [x] Run 3 seeds per result and report the mean and range.
- [x] Move from one notebook to PyTorch scripts (data, train, ood, eval) with tests that the splits never share a lesion and that scores point the right way.

**Done when** one command reproduces every number within the reported run-to-run variation (run locally on CPU), and a short note explains why the old 4.1% AUROC was wrong.

## Phase 1: Data engineering (about 1 week)

Images get the same medallion treatment as reckoner, so the pipeline is the data engineering proof, not a side step.

- [x] **Bronze:** raw HAM10000 and ISIC images and metadata as delivered, in a Unity Catalog volume, with a manifest and checksums (the reckoner pattern). Auto Loader picks up new images. (Built: ingest is a job task that lands files in the volume, and Auto Loader reads them into the three bronze tables; in the one successful update it read all 22,657 image files. Picking up only new files was exercised on 2026-10-04 by the v2 data update (job run 708528812450324): bronze_images grew from 22,657 to 27,656 rows, and the update's flow metrics show exactly the 4,999 new Barcelona files read, `results/phase2/v2/data_checks.json`.)
- [x] **Silver:** decoded, resized to 224, duplicates removed, lesion-level split wherever the data is used for training, site attached, and skin type attached where ISIC records it, as Delta tables built in PySpark. Sites used only for scoring need de-duplication, not a split. (Built: silver keeps the latest row per image ID; a duplicate file under two IDs fails the `no_duplicate_files` gate rather than being silently dropped.)
- [x] **Gold:** an embeddings table (image, model version, feature vector), per-site and per-skin-type feature statistics, and the baseline score distributions the drift job compares against. Phase 1 computes embeddings with the pretrained ImageNet EfficientNet-B0 (model version `imagenet-effb0`), because no registered model exists yet; Phase 2 recomputes them with the registered model.
- [x] Build it as one Lakeflow Declarative Pipeline, with expectations as the gates: no lesion in two splits, class counts within expected ranges, no missing labels, failed decodes quarantined rather than dropped. (Built: the pipeline holds bronze, silver and the 11 gates; gold is a job task after it, because it needs torch.)
- [x] Record each image's license and attribution, and keep only images whose license allows this use.

Sources and route, decided after the week 1 Databricks checks:

- **Sites:** Barcelona (BCN20000, collection 249, capped at 5,000 images by whole lesions, chosen with a fixed seed recorded in `config/sites.json` with a fingerprint of the selection), Buenos Aires (HIBA, 251), MSK (287 and 289) and PAD-UFES-20 (406, smartphone photos).
- **HAM10000** comes from ISIC collection 212 by image ID, because Databricks Free Edition cannot reach Harvard Dataverse. ISIC serves these images re-encoded at stronger JPEG compression, so they are not byte-identical to Phase 0's files; the manifest records our own SHA-256 per file. `HAM10000_metadata.csv` is uploaded to the volume once and checked against Dataverse's published MD5, so the Phase 0 lesion split is reproduced exactly (fingerprint `cc2b196cd5bf58ad`). No HAM10000 image may appear in a site table.
- **Ingestion:** a job task downloads each file to `/tmp`, checks it, and copies it into the volume with `shutil.copyfile` (direct writes into a volume failed on large files). Auto Loader then picks up what lands in the volume.
- **Deployment:** a committed job and pipeline definition created with the Databricks CLI, because bundles have not been checked on Free Edition yet.

**Done when** one command rebuilds bronze to gold and a broken input fails a gate loudly.

## Phase 2: ML (1 to 1.5 weeks)

This is where the project becomes real ML work: proper federated training and OOD detection tested on a realistic shift.

- [x] Train on Databricks serverless GPU (1x A10G: 981 images/s synthetic and 397 images/s on real silver images in the check run, `results/phase2/gpu_check.json`), with Colab Pro as the backup. Log every run to Databricks MLflow and register the chosen model in Unity Catalog. (Done: all Phase 2 training ran on serverless GPU and is logged to MLflow. Registering the chosen model in Unity Catalog is moved to Phase 3: the registry's champion/challenger loop and the serving API are built there, and the gold recompute depends on it.)
- [x] (Settled 2026-12-03. **Baseline: done.** `workspace.cdm.gold_drift_baseline` holds 3,210 validation OOD scores from the registered model's bundle, `v2-ensemble-cpu-d7191f4`, scored on serverless CPU by the monthly job (`results/phase3/lineage/spark_writes_spec.json`). **Embeddings: dropped** (owner, 2026-12-03, tick or drop): no committed run recomputes `gold_embeddings` with the registered model (it holds the Phase 1 `imagenet-effb0` features), and the drift job reads the OOD scores, not the embeddings.) **Moved to Phase 3 (2026-10-05):** Recompute the gold embeddings and baseline score distributions with the registered model. Reason: it needs the registered model, and Phase 2 showed scores must be computed on the same hardware as the monitoring job, so the baseline is built with the Phase 3 CPU setup.
- [x] Tune the centralized model on validation only (seed 0, one change per run, kept only if pooled validation balanced accuracy rises by at least 1 point without hurting macro AUROC or melanoma sensitivity): larger stored images with random resized crops, rotations and colour jitter; about 25 epochs with warmup, cosine learning rate and label smoothing; EfficientNet-B3 at 300 px; test-time flip averaging. Test is scored once, at the end. Federated runs use the winning configuration. (Done: `results/phase2/ladder/`; the control configuration, B0 at 224 px with the centre view, won; no rung passed the keep rule)
- [x] Barcelona and MSK get lesion-level train, validation and test splits in silver, with gates; HAM10000's split must stay at fingerprint `cc2b196cd5bf58ad` (gate shown passing). At every site except HAM10000, "Squamous cell carcinoma, NOS" becomes unlabelled and scoring-only, because it can be invasive SCC, which HAM10000's akiec class does not include; HAM10000 keeps its own labels. (Done: silver splits and gates in Phase 2 stage 1; HAM fingerprint gate passing, `results/phase2/stage1_silver.json`, and again after v2, `results/phase2/v2/data_checks.json`)
- [x] Federated training with Flower: one client per site (HAM10000 Vienna, HAM10000 Queensland, Barcelona, MSK), 20 or more rounds, FedAvg against FedProx. Centralized and federated models are compared on the same pooled test set: the test splits of all four clients. (Done: v1 `results/phase2/overnight/`, v2 `results/phase2/v2/`)
  - How it runs (decided 2026-10-02): aggregation uses Flower's own FedAvg and FedProx strategies (`flwr==1.39.0`), but the four clients train one after another in one process on one GPU, not through Flower's Ray simulation engine. Each round's model is scored on pooled validation and the best round is kept, the same rule as centralized training's best epoch; a real federated deployment could not see pooled validation data, so this selection is a simulation convenience, and it is stated wherever federated results appear.
- [x] v2 data (decided 2026-10-04): Barcelona's cap rises from 5,000 to 10,000 images by the same seeded whole-lesion selection (fingerprint `4129a90a0e5f3aed`, 9,999 images), so v1's 5,000 are a subset. Every v1 lesion keeps its split (`config/splits_v1.csv`, gate `frozen_splits_kept`); only new lesions are assigned; HAM10000's fingerprint is unchanged. The pipeline update that lands the new images is also Phase 1's deferred check that Auto Loader picks up only new files.
- [x] v2 models: 3 centralized and 6 federated runs (FedAvg and FedProx, 3 seeds each) with v1's configuration and FedAvg's standard image-count weighting; each client's share of training images and aggregation weight, and the bordered share, are reported. The keep rule is applied once, on the centralized models: v2 replaces v1 only if, on v1's exact validation images (mean of 3 seeds), pooled balanced accuracy rises by at least 1 point and no client's falls by more than 3 points, decided and committed before any v2 test look. Whichever data version wins is used by all three setups in the drift table, so the centralized vs federated comparison is not mixed with a data change; federated v1 vs v2 validation results are reported for information. Test: one look per v2 model, compared with v1 on v1's exact test images, with the full v2 test set as a second, separately labelled row. The drift table runs once, on the final models. (Done: `results/phase2/v2/decision.json` (v2 kept), `results/phase2/v2/test/final_test.json`; the drift table ran on the v2 models)
- [x] OOD on held-out sites (real): Buenos Aires (new hospital) and PAD-UFES-20 (new hospital, smartphone photos); PathMNIST and CIFAR-10 as benchmark sets. Held-out accuracy is reported only on classes that map cleanly to HAM10000's (not "SCC, NOS"); PAD-UFES-20 has no df or vasc images. (Done for OOD: `results/phase2/drift/v2/table.json`. Seven-class held-out accuracy: done in the analysis look, part B (job run 138750679720121, exported 2026-10-20): `results/phase2/analysis_look/results.json`.)
- [x] One results table: 4 detectors (Mahalanobis, Gram, max softmax, energy) by shift by centralized vs federated, AUROC and FPR@95TPR, mean and range over 3 seeds, with the run-to-run spread. Mahalanobis's PCA size is chosen on validation data only. (Done: `results/phase2/drift/v2/table.md`; Mahalanobis shipped by the pre-set rule, a near tie with Gram)
- [x] Accuracy and drift reported per Fitzpatrick skin type where a site has at least 100 images of that type; smaller groups are listed with counts only. Skin type is recorded only at Buenos Aires and PAD-UFES-20, with 98 images of types IV to VI in total, too few to judge darker skin. (Done: drift by type in the analysis look part A, `results/phase2/analysis_look/skin_type_drift.json`; accuracy by type in part B, `results/phase2/analysis_look/results.json`; within each site only, types I to III.)
- [x] (Done 2026-10-23: the monthly job reports each month's accuracy a month later.) **Moved to Phase 3 (2026-10-05):** Label delay: the monitor watches drift without labels first, then checks accuracy once diagnoses for that batch are released. Reason: it describes how the monthly monitoring job sequences drift and accuracy checks, which is built in Phase 3.
- [x] (Done 2026-10-22 in research Phase D: confusion matrices by site and skin type in `results/research/d_review/results.json`; the worst-miss worksheet is built and **not yet reviewed**.) Error analysis: confusion matrix, which classes, sites and skin types fail, and a look at the 20 worst misses. (Partly done: the 20 worst missed melanomas are in the analysis look part B. **Moved to research Phase D (2026-10-20):** the confusion matrices by site and skin type and the reviewed worst-miss list, built as the human-review worksheet.)
- [x] (Done 2026-10-23 in Phase 3: `results/phase3/serving/`.) **Moved to Phase 3 (2026-10-05):** Risk-coverage and abstain workload: for the shipped model and detector, accuracy and balanced accuracy against coverage when the least confident or most out-of-distribution images are abstained on, per site, and the share of images sent to human review at the abstain threshold Phase 3 will use. Computed on validation to set the threshold, then reported once on test and the held-out sites. Reason: the abstain threshold is set for the Phase 3 API, and Phase 2 showed scores must be computed on the serving hardware to be comparable.
- [x] Triage operating point (triage framing, not a clinical claim): for the shipped model, the melanoma-probability threshold set on validation for at least 95% melanoma sensitivity, committed before test; then, once on test (own lock per model), melanoma sensitivity, specificity and referral rate with bootstrap intervals by lesion, per client and on Buenos Aires and PAD-UFES-20. (Done: `results/phase2/triage/threshold.json` committed before `results/phase2/triage/test.json`; sensitivity held on the client test split and fell 14 to 17 points at the external sites)
- [x] Optional, CPU: simulated local recalibration at Buenos Aires (decided 2026-10-04), as evidence for the PCCP modification protocol, not a change to the shipped model. Its lesions are split 50/50 with a fixed seed; the 95%-sensitivity threshold is set on one half and sensitivity, specificity and referral rate are reported on the other with bootstrap intervals; repeated for 20 random splits, reporting mean and range. PAD-UFES-20 is excluded (52 melanomas). The spec is committed before it runs, after batch drift and label provenance. (Done: job run 485412553188780, `results/phase2/ba_recalibration/results.json`. Its halves are split by lesion, and 199 of 623 Buenos Aires patients have more than one lesion, so the local threshold's result is, if anything, optimistic: `docs/silent-failures.md` #9.)
- [x] Patient-level split check (added 2026-10-20): splits are by lesion, so a patient's lesions can sit in two splits. Only MSK collection 289 among the clients records patient IDs: 47 patients span splits, documented in `config/patient_overlap_v1.csv` and allowed by a new gate that fails on any other; HAM10000, Barcelona and MSK 287 cannot be checked. Not re-split (that would move frozen v1 lesions). Measured test effect is small: `results/phase2/patient_overlap/patient_overlap.json`, `docs/silent-failures.md` #9.
- [x] Label provenance: from ISIC's diagnosis_confirm_type and HAM10000's dx_type, the share of diagnoses confirmed by histopathology vs other methods, per site and class. (Done: `results/phase2/label_provenance/label_provenance.json`)

**Done when** the results table is fully logged and you can say which detector to ship and why. The rule, fixed before any Phase 2 result: ship the detector with the highest mean AUROC on the two real held-out sites, with FPR@95TPR breaking ties; the benchmark sets are secondary.

## Research extension: Phases A to F (added 2026-10-20, approved)

Aimed at research informatics work: research-ready OMOP data with a data dictionary and lineage, a vision-language baseline, subgroup evaluation, interpretability with human review, multimodal fusion, and a cohort contract. The full plan, with files, tables, risks and estimates, is [docs/research_extension_plan.md](docs/research_extension_plan.md). It runs after Phase 2 and before Phase 3. Phase 6 is Later, not required (owner, 2026-12-05).

Rules on top of CLAUDE.md: each phase is its own branch and PR with CI green; every reported number comes from a committed results file that is also logged in MLflow (`scripts/log_evidence.py`, index `results/mlflow_runs.json`); every new test look has a spec committed first and its own lock; intervals resample by patient where ISIC records one, by lesion elsewhere, and test results carry a row without the documented cross-split patients.

- [x] **A: OMOP and SNOMED CT gold tables.** Every diagnosis, sex, body site, diagnosis-confirmation and modality value mapped to a cited OMOP concept (looked up in Athena, never from memory; unverified rows get concept 0 and are listed); OMOP-style person, condition_occurrence, procedure_occurrence, image_occurrence (OHDSI medical imaging extension proposal), observation_period, concept and cdm_source tables (the observation table first listed here was dropped: every mapped field has a home in another table, so it would be empty) built in the pipeline from silver, all labelled sources; `docs/data_dictionary.md`; quality checks as gates and tests; Unity Catalog lineage silver to OMOP. Person is one per lesion where no patient ID exists (an assumption), and dates are placeholders (documented). **Done when** one pipeline update builds every table with all OMOP gates passing, every value is mapped or listed as unverified, and the dictionary covers every column.
- [x] **B: BiomedCLIP baseline.** (Done 2026-10-22: `results/research/b_vlm/`, logged to MLflow.) Zero-shot and a 3-seed linear probe on the same client test split as the shipped model; balanced accuracy and melanoma sensitivity with bootstrap intervals for both models; Mahalanobis, max softmax and energy on BiomedCLIP features against the same OOD sets (Gram does not apply to a ViT as built). Research use only, per its model card: never served. **Done when** the spec is committed before the test look and the comparison is logged and committed.
- [x] **C: Subgroups.** (Done 2026-10-22: `results/research/c_subgroups/`, logged to MLflow.) Performance and drift by age band, sex and body site for both models, with intervals; groups under 100 images get counts and a warning only. HAM10000 has no skin type; the existing within-site skin-type results are restated, and Fitzpatrick17k is a follow-up only. **Done when** the subgroup table is logged and committed.
- [x] **D: Grad-CAM and human review.** (Done 2026-10-22: `results/research/d_review/`; the worksheet is built, and "reviewed" waits for a reviewer.) Grad-CAM for the shipped EfficientNet with a weight-randomization sanity test; a review worksheet of the worst misclassifications and most out-of-distribution images (image, heatmap, labels, scores, attribution, blank reviewer notes); confusion matrices by site and skin type (closes Phase 2's error analysis). Images stay in the volume and MLflow, not git. **Done when** the worksheet exists and the sanity test passes in CI.
- [x] **E: Multimodal fusion.** (Done 2026-10-22: `results/research/e_fusion/`, logged to MLflow.) Image embeddings plus age, sex and body site, against image-only with the same head on the same embeddings and a metadata-only baseline, 3 seeds, same splits; reported as measured even if fusion does not help. **Done when** all three are logged with intervals and committed.
- [ ] (Reviewed by the owner, 2026-12-04; not ticked until governed-clinical-agent's plan notes the item, see below.) **F: Cohort contract (plan only).** `docs/cohort_contract.md`: how the OMOP tables would be exposed to governed-clinical-agent through the G2 cohort service (approved 2026-10-22, replacing the first plan's fixed query templates; see the decisions log), with the table contract, small-cell suppression, audit and groundedness. **Done when** you have reviewed it.

### Detailed plans for B to F (updated 2026-10-22)

The full first plan is in [docs/research_extension_plan.md](docs/research_extension_plan.md). These notes bring it up to date with what Phases A and G built, and say what each phase needs from the owner. **No training has run for any of them.** CPU-only prep is marked "prep done".

**Shared rules.** Each phase commits a `spec.json` with `committed_before_running: true` before any test look (docs/EVAL_PLAN.md section 6). Results land in `results/research/<phase>/` and are logged with `scripts/log_evidence.py`. Intervals resample by patient where ISIC records one and by lesion elsewhere. Every test result also gets a row without the 47 documented MSK patients.

**B: BiomedCLIP baseline.**
- *Approved 2026-10-22:* Databricks serverless GPU, capped at 2 GPU hours in total; stop and report if it would go over. One notebook embeds every silver image once plus the OOD sets; the probes then run on CPU. The `vlm` extra (open_clip) is pinned on the serverless image.
- *Steps:*
  1. `src/cdm/vlm.py`: load BiomedCLIP at a pinned revision, embed, zero-shot with prompt templates.
  2. `src/cdm/probe.py`: a torch linear head on frozen embeddings, 3 seeds.
  3. Embeddings written to `workspace.cdm.gold_vlm_embeddings` (model version `biomedclip-9f341de`); the analysis reads the job's files in the volume. *Changed 2026-10-22 (approved, see the decisions log):* this plan said append to `gold_embeddings`, but the Phase 1 gold task overwrites that table on every run, which would delete appended rows.
  4. Prompts and probe hyperparameters chosen on validation, then the spec.
  5. One test look: balanced accuracy and melanoma sensitivity with intervals, next to the shipped v2 ensemble's committed numbers. It runs as a Databricks serverless CPU job (`databricks/vlm_look_job.json`), after a dry run on validation that measures time and peak memory; the lock is written only after the results are saved, so a crash cannot use up the look.
  6. Drift: Mahalanobis (PCA by Phase 2's method D), max softmax and energy on BiomedCLIP features against Buenos Aires, PAD-UFES-20, PathMNIST and CIFAR-10. Gram is stated as not applicable to a ViT.
- *Caveat in every table:* BiomedCLIP's pretraining (PMC-15M) may include figures of these images, so "zero-shot" cannot be shown to be unseen.
- *Done when:* spec, results and MLflow run are committed; CI has a fake-model test that scores point the right way.

**C: Subgroups.**
- *Prep done:* `cdm.eval.subgroup_table` (minimum 100 images per group, and 100 melanoma images for melanoma sensitivity; smaller groups get counts and a warning), with a test.
- *Needs from the owner:* nothing for the shipped model, because it reads the committed `results/phase2/analysis_look/predictions.csv.gz` and person and site concepts from `workspace.cdm.omop_*` (read-only). The BiomedCLIP rows wait for B.
- *Steps:*
  1. Spec: age bands from `age_approx`, sex concepts, body-site concepts (Phase A), skin type where recorded.
  2. `scripts/subgroups.py` joins predictions to OMOP by ISIC ID.
  3. One table per model with intervals and warnings.
  4. Restate the existing skin-type drift finding (98 images of types IV to VI) without new claims.
- *Done when:* the subgroup table is logged and committed. (The Phase 2 skin-type item is already ticked; C adds age, sex and body site.)

**D: Grad-CAM and review worksheet.**
- *Prep done:* `cdm.explain` (Grad-CAM on EfficientNet's last block; `randomized_copy` and `randomization_check`, the weight-randomization sanity check), with tests on a model whose evidence is known and on an untrained EfficientNet-B0 for shapes.
- *Needs from the owner:* a CPU Databricks job (no GPU needed for a few hundred images) that loads the shipped checkpoints from the volume.
- *Steps:*
  1. Spec: which images (the 20 worst misses per class, and the most OOD by Mahalanobis).
  2. `databricks/notebooks/review_worksheet.py` writes heatmaps to `/Volumes/workspace/cdm/raw/review/<run>/` and an HTML worksheet as an MLflow artifact.
  3. `workspace.cdm.gold_review_worksheet` gets a blank `reviewer_notes` column.
  4. The repo holds a CSV of IDs and values only.
  5. Maps whose randomization correlation is high are flagged, not interpreted.
- *Done when:* the worksheet exists, the sanity test passes in CI (it does now on a toy model; it has not yet been shown meaningful on the shipped B0), and the Phase 2 error-analysis item is ticked. "Reviewed" waits for a real reviewer.

**E: Fusion.**
- *Needs:* B's embeddings and the EfficientNet penultimate embeddings already in `gold_embeddings`. CPU heads; no GPU.
- *Steps:* same head type on the same embeddings for image-only, metadata-only and image + metadata (age, sex and body-site concepts from OMOP, plus missing-value indicators); 3 seeds; selection on validation; one test look; external sites separately; the MSK patient-overlap row, since shared age and sex are what fusion could exploit.
- *Done when:* all three are logged with intervals and a README section states the result, including "no gain" if that is what it is.

**F: Cohort contract.**
- *Prep done:* [docs/cohort_contract.md](docs/cohort_contract.md), a draft. It now routes the agent through the G2 cohort service (library phenotypes run autonomously; new definitions are gated on a human approval by hash) instead of new SQL templates.
- *Done when:* the owner has reviewed it and the agent repo's plan notes the item.
- *Checked 2026-11-25, not done:* the decisions log records the owner's approval of the routing (2026-10-22: the agent reaches the OMOP tables only through the G2 service), but no review of `docs/cohort_contract.md` itself is recorded, and whether governed-clinical-agent's plan notes the item was not checked (that repository is outside this session). Asked under "Questions for the owner" in `docs/PROGRESS.md`.
- *Checked 2026-12-04, half done:* the owner said "Phase F: reviewed" (2026-12-04), which meets the first half. Whether governed-clinical-agent's plan notes the item is still unchecked (that repository is outside this session).

**Order:** C (CPU, shipped model) and F (review) can go first; B is approved (capped at 2 GPU hours); D needs a CPU job; E needs B.

## Research extension: Phase G, research informatics services (added 2026-10-21)

Phase G turns the OMOP tables from Phase A into a small research data service. It covers the parts of research informatics that a model alone does not show: an evaluation protocol, governance evidence, tracked investigator requests, a governed cohort and feasibility service with a phenotype library, FAIR packaging, service metrics, clinical text extraction, and a public demo. It is a portfolio build on public data (ISIC, HAM10000, MTSamples) and synthetic requests. It is not a clinical service, and the docs say so.

**Order:** A, then G1 to G6, then B to F as planned. G2 and G6 need Phase A's tables. G4 needs G1's issue form and G2's audit log. G5 needs Phase A's concept map. Everything else is independent.

**Rules on top of the A to F rules:**
- One PR per item. Never push to `main`. Merge only under the owner's merge rules (given 2026-10-21: stack order, merge commits, green CI, a diff check and a fresh review first). Ruff, mypy and pytest pass before every push.
- CI makes no live LLM calls.
- Stop and ask before:
  - anything that costs money, including a Databricks re-ingest, a pipeline run or GPU time;
  - any public deployment;
  - installing system software;
  - anything that needs your login.
- No SNOMED codes or names, vocabulary files, caches, pickles or `.env` in git. OMOP concept IDs only.
- **Exception to the zero-cost rule (your instruction, 2026-10-21; made permanent 2026-10-22, see the decisions log):** G5 and evals may call Claude Haiku through `ANTHROPIC_API_KEY` in `.env`, capped at $5 in total across the project. CLAUDE.md records the same exception. Spend is logged per call in one log (`~/.cdm/llm_spend.jsonl`) and reported at each checkpoint. No other paid keys.

**Job description lines covered:**

| Code | Line |
| --- | --- |
| DE-pipe | Research data pipelines with documented definitions, quality checks, metadata, lineage, FAIR reuse |
| DE-gov | Governed access workflows |
| DE-cohort | Cohort discovery, phenotyping, trial feasibility |
| DE-req | Investigator needs turned into scoped, tracked requests |
| DE-ehr | EHR integration, longitudinal tracking, research-ready datasets, real-world evidence, FHIR/OMOP |
| AI-ie | AI methods: information extraction, LLM/VLM |
| AI-eval | Evaluation plans: baselines, splits, human review, error analysis, subgroups, bias |
| AI-svc | Maintainable services with tests, monitoring, docs |
| AI-gov | Governance evidence and escalation |
| SUP | Investigator support: demos, training, reusable examples |
| MET | Service metrics: turnaround, output quality, reuse, model performance, feedback |

| Item | Effort | Depends on | Covers |
| --- | --- | --- | --- |
| G1 Docs: eval protocol, governance packet, request form and board | 0.5 day | none | AI-eval, AI-gov, DE-gov, DE-req |
| G2 Governed cohort and feasibility service, phenotype library | 1 to 1.5 days | A | DE-cohort, DE-gov, AI-svc, AI-gov, DE-ehr |
| G3 FAIR packaging and quickstart notebook | 0.5 day | A, G2 | DE-pipe, SUP |
| G4 Service metrics page | 0.5 day | G1, G2 | MET, AI-svc |
| G5 Clinical text extraction to OMOP fields | 1 to 1.5 days, plus your labelling | A | AI-ie, AI-eval, DE-ehr |
| G6 Public Streamlit cohort demo and walkthrough script | 0.5 day | G2, license check | SUP, DE-cohort |

- [x] **G1: Docs, quick wins.** (Checked 2026-11-25: `docs/EVAL_PLAN.md` and `docs/governance.md` are on `main`; `.github/ISSUE_TEMPLATE/data_request.yml` is checked by `tests/test_issue_form.py`; issues #8 to #14 were filed from the form, labelled `data-request` and `synthetic`.)
  - `docs/EVAL_PLAN.md`, written as a study protocol: baselines, splits, human review, error analysis, reproducibility, subgroups and bias, failure criteria.
  - `docs/governance.md`: public and restricted access tiers, a data use checklist, risk tiering and the escalation path.
  - `.github/ISSUE_TEMPLATE/data_request.yml`: question, cohort, data needed, approval status. Plus a GitHub project board: [Research data requests](https://github.com/users/erjonb19/projects/2), created 2026-10-21; the form adds each new request to it.
  - **Done when** the docs are merged and a test request issue renders from the form.
- [x] **G2: Governed cohort and feasibility service** (`src/cdm/cohort.py`). (Checked 2026-11-25: `tests/test_cohort.py` covers refusal outside the allowlist, unapproved and changed definitions by hash, small-cell and subtraction suppression, and the hash-chained audit log; `results/research/g2_cohort/audit.jsonl` records 12 runs of five phenotypes against `workspace.cdm.omop_*`, the Phase A tables, for the synthetic requests #8 to #14. All 12 runs used the v1 definitions under stand-in approvals (recorded in `synthetic_approvals.jsonl` and in the audit log); the owner's own approvals (2026-10-23, `phenotypes/approvals.jsonl`) cover v2, and no v2 run is logged yet.)
  - Cohort definitions are versioned YAML files in `phenotypes/`, built only from allowlisted OMOP tables, columns and operators. No free SQL.
  - A definition runs only once a recorded human has approved that exact version, by hash.
  - Every request, approval, run and refusal goes to an append-only audit log.
  - Counts under 11 are suppressed, including counts that could be recovered by subtracting one from another.
  - It is written against generic OMOP CDM v5.4 column names, so it can later point at the intake platform's OMOP. It runs on DuckDB locally and in CI, and on Databricks SQL in the workspace.
  - The pattern comes from `Security-Constrained-Agent-Runtime`, which is read only and not modified.
  - **Done when** tests cover refusal of non-allowlisted fields, unapproved and changed definitions, suppression including the subtraction case, and the audit trail, and at least three phenotypes run on the Phase A tables.
- [x] **G3: FAIR packaging.** (Checked 2026-11-25: `metadata/dataset.jsonld`, `CITATION.cff` and `.zenodo.json` are validated by `tests/test_fair.py`, and `notebooks/quickstart.ipynb` runs offline in `tests/test_quickstart.py`, both in CI's pytest step.)
  - Dataset metadata: DCAT/schema.org JSON-LD, plus a `CITATION.cff`.
  - `notebooks/quickstart.ipynb`, which runs on the public demo extract.
  - A Zenodo-ready release: `.zenodo.json` and a release checklist. You connect Zenodo to GitHub; it needs your login. (Released 2026-10-23 by the owner's approval: v1.0.0, DOI 10.5281/zenodo.23600426; concept DOI 10.5281/zenodo.23600425.)
  - **Done when** the metadata validates in CI and the notebook runs in CI.
- [x] **G4: Service metrics page** (`scripts/service_metrics.py` to `docs/service_metrics.md`). (Checked 2026-11-25: one command regenerates the page; `tests/test_service_metrics.py` checks its numbers against fixtures and the committed page against its model rows.)
  - Request turnaround from the issue tracker.
  - Cohort output quality from the gates and audit log.
  - Method reuse: phenotype runs per definition.
  - Model performance where it holds and where it does not: rows read from committed results files (`config/service_metrics.json`), each with the date it was first committed. Not a trend line, because the rows are different test sets. (Changed 2026-10-22 from "over time, from `results/mlflow_runs.json`", which would have drawn different test sets as one line.)
  - Every number comes from committed sources; request numbers from a committed snapshot of the issue tracker. Synthetic requests are labelled synthetic.
  - **Done when** the page regenerates from one command and a test checks its numbers against fixtures.
- [x] **G5: Clinical text extraction.** (Done 2026-10-23: 67 scoring notes scored, `results/research/g5_extraction/score.json`, logged to MLflow; $0.0265 of Haiku in total. Labels pre-annotated by Claude, human-reviewed (`label_provenance.json`). The per-error label review is not done.)
  - Haiku extracts diagnosis, body site and confirmation method from MTSamples notes about skin lesions (dermatology, skin pathology, and other specialties that name a skin-lesion diagnosis, biopsy or lesion; widened 2026-10-22, see the decisions log) into OMOP fields, using Phase A's concept map.
  - It is scored against a 50 to 100 note labelling sheet that you label: per-field accuracy on the concept, precision and recall of "stated" (docs/EVAL_PLAN.md section 5), and an error analysis.
  - A loader interface lets MIMIC-IV-Note swap in later, with code and aggregates only in the repo.
  - The MTSamples license is checked first. If it does not allow redistribution, the note text stays out of git.
  - **Done when** the labelled set is scored, the results are logged in MLflow, and the spend is reported.
- [x] **G6: Public Streamlit demo** of the cohort service. (Done 2026-10-22: https://cdm-cohort-demo.streamlit.app/)
  - It shows source labels and OMOP concept IDs only, never SNOMED names.
  - The ISIC and HAM10000 metadata licenses are checked first (done: counts-only, non-commercial use with attribution fits). Deployment approved 2026-10-22.
  - `docs/demo_walkthrough.md`: a 3-minute walkthrough you can record.
  - **Done when** the app is live on Streamlit Community Cloud.

## Phase 3: Serving and MLOps (about 1 week)

The model becomes a service with a threshold, a schedule and a CI gate, which is what production ML and forward deployed roles look for.

- [ ] (Closed 2026-10-22 as attempted, not done: parity failed under the amended rule; the owner chose PyTorch on CPU for serving. See the decisions log and `results/phase3/onnx/`.) Export to ONNX, confirm outputs match PyTorch within tolerance, and benchmark ONNX Runtime against PyTorch on CPU (p50 and p95 latency).
- [x] (Done 2026-10-23: `app/api`, tested in CI and in Docker; `results/phase3/serving/`.) FastAPI `/predict` returns the label, class probabilities, the OOD score, and an abstain flag when the score passes a threshold chosen on validation data.
- [ ] Docker image, deployed free on Render. (Image built and smoke-tested in CI. Blocked 2026-10-23: no free host fits; see the decisions log, 2026-10-23 afternoon.)
- [ ] (Built 2026-10-23: `databricks/monthly_drift_job.json`, 12-month replay in `results/phase3/monthly/`; ticked after the first scheduled run. New ISIC images are counted each month, not downloaded or scored.) Monthly Lakeflow Job: pulls the month's replayed and new ISIC images, scores them, compares the score distribution to the gold baseline (population stability index and a KS test), writes a gold drift table, and flags past a set threshold.
- [ ] (Dropped 2026-11-03 by the owner, not done: a CPU refit missed the GPU fit's normalizer by up to 11.8% in Phase 2, so Gram is not expected to be usable on the serving hardware. See the decisions log.) Gram as a backup detector (decided 2026-10-04): the monthly job scores Gram alongside the shipped Mahalanobis detector and logs both, because Phase 2's ship rule picked Mahalanobis by 0.18 AUROC points, within the seed spread, and Gram had the lower false-alarm rate on the real sites. Gram is not usable as a CPU backup unless it is refit and checked on the serving hardware: in Phase 2 a CPU refit missed the GPU fit's normalizer by up to 11.8% (tolerance 0.1%).
- [ ] (Closed 2026-11-03 as superseded, not done: the shipped serving bundle fits each seed's Mahalanobis detector on CPU features (`databricks/notebooks/serving_bundle.py`), so a GPU-fit detector is not what is served. See the decisions log.) Test the actual serving setup (decided 2026-10-05): the detector fitted on GPU (its saved PCA, class means and precision matrix) applied to features computed on CPU, with the same score-match check as Phase 2's batch-drift reference (Spearman >= 0.999 and 99% of images within 1% relative difference). Phase 2 checked only a CPU refit against the GPU scores.
- [ ] Batch-level drift detection (decided 2026-10-04, moved from Phase 2 on 2026-10-05 after the CPU and GPU scores did not match): the spec in `results/phase2/batch_drift/spec.json` (shipped Mahalanobis detector; reference = validation scores; batches of 25, 50, 100 and 200 with 0%, 10%, 25%, 50% and 100% Buenos Aires or PAD-UFES-20 images, the rest from the in-distribution test split; two-sample KS at alpha 0.01; 1,000 batches per cell; false-alarm finding above 2%), with the baseline and every batch scored on the same CPU setup the monitoring job uses. CPU re-scoring of test and new-site images does not reopen the detector choice: Mahalanobis stays shipped. Any AUROC computed from CPU scores is reported only as a reproducibility check against the Phase 2 GPU table, never as a replacement.
- [x] (Done 2026-10-23 in the monthly job: `cdm.monitor.by_skin_type`.) Per-skin-type drift alerts: the monthly job also computes PSI and KS per Fitzpatrick type wherever that month has at least 100 images of the type (the Phase 2 rule); smaller groups are logged with counts only and never alert.
- [x] (Done 2026-10-23 for the monthly job: `workspace.cdm.gold_prediction_audit`; the API keeps counts only, the owner's condition.) Prediction audit table: every prediction from the monthly job and the API is written to a gold audit table (request ID, model version and registry URI, input SHA-256, label, class probabilities, OOD score, abstain flag, timestamp). The API appends to a volume file that Auto Loader ingests, so the free Render tier needs no database connection.
- [ ] (Status 2026-11-25: backlog item 7, not done. The owner decided on 2026-11-10 to load the champion through the registry so lineage gets the model-to-audit edge; on 2026-11-24 it turned out the monthly job loads no model after replay month 12, so that edge can only come from a scoring run, an owner decision recorded under item 7. History: partly done 2026-10-23: the model is registered as `workspace.cdm.skin_lesion_classifier` v1, alias champion, with its training input logged; `results/phase3/lineage/lineage.json` has 31 table-lineage edges, bronze -> silver -> OMOP and the cost table. 2026-10-23: the audit and drift tables were rewritten through Spark, and `results/phase3/lineage/spark_writes_edges.json` has edges from silver into the audit and baseline tables and from both into the monthly table. Gap: no edge from the registered model to the audit table (the monthly job does not load the model through the registry); no screenshot.) Unity Catalog lineage shown end to end: bronze → silver → gold → registered model → audit table, with a screenshot and the lineage query in the runbook.
- [ ] (Status 2026-11-25: backlog item 7, not done; no billing refresh since the one below, which needs a Databricks query the owner runs. History: partly done; refreshed 2026-10-23 with billing to 2026-10-22 23:00 UTC: `scripts/cost_table.py` builds `workspace.cdm.gold_job_costs` (34.3 GPU and 26.7 CPU DBUs billed so far across all job runs and pipeline updates, $31.62 at list price; Free Edition charges nothing); `results/phase3/costs/result_costs.json` traces 13 of the 31 results files that name a job run (12 runs, 5.4 DBUs, $2.08). The other 18 ran after the billing cutoff. Ticked when a refresh covers them.) Per-run cost tracking: GPU DBU and run time for every job run, read from the system billing and jobs tables and written to a gold cost table, so each result can be traced to what it cost.
- [ ] Ingest stores ISIC's diagnosis_confirm_type in bronze and silver (schema change, with a bronze metadata refresh), so label provenance is tracked monthly.
- [ ] Staged shifts scored for time to detect and false alarm rate.
- [x] (Done 2026-10-23: one run under `results/phase3/retrain/spec.json`; the challenger gained 6.2 points at Buenos Aires but lost 1.6 on client validation, past the 1.0 limit, so it was not promoted and the registry did not change. `results/phase3/retrain/decision.json`.) Retraining loop: a confirmed drift trains a challenger, which replaces the current model in the Unity Catalog registry only if it wins on held-out data.
- [x] (Done 2026-10-23: `tests/test_eval_gate.py` with floors in `config/eval_gate.json`: client test macro AUROC and balanced accuracy, balanced accuracy at both new hospitals, and test review workload. It reads committed results, so a regression fails once worse numbers are committed.) CI: pytest on every push plus a small eval gate that fails the build if AUROC drops, copied from the governed agent's setup.

**Done when** the API is built and smoke-tested in Docker CI (the public deploy is blocked by free hosting limits; decisions log 2026-10-23), the drift job has one green scheduled run, and CI blocks a regression. (Amended 2026-11-03; it said "the API has a live URL".)

## Phase 4: LLM layer (about 1 week)

An LLM turns a drift alarm into a report a clinical ops lead can act on, and every number in it is checked against the data.

*Status 2026-11-25 (backlog item 8): everything below is built and tested without a model call, and no box is ticked yet; the Gemini eval run and the LLM-written report wait on owner step S18, and the review on S19. The Done when is not met.*

- [ ] (Built, not run: `cdm.incident`'s Gemini writer and `.github/workflows/incident-eval.yml`; no LLM has been called. A deterministic template writer, a baseline, wrote the one report queued so far.) When the drift job flags, Gemini on the free tier writes an incident report in 8D structure: the problem (what shifted and which classes), containment (hold or abstain), root cause, the permanent fix (relabel a sample or retrain), how the fix was checked, and how to prevent a repeat.
- [ ] (Built 2026-11-24, open until it scores a real eval run, as backlog item 8 records: `cdm.groundedness`, written fresh here rather than reused, since CLAUDE.md says to read the other repos for the pattern and write fresh code; its rounding and percent rules are in `results/phase4/eval_spec.json`; it passes replay month 9's queued template report, 19 numbers, none unmatched.) Groundedness check: every number in the report must match the drift table, reusing the governed agent's groundedness check.
- [ ] (Built, not run: 30 staged scenarios in `results/phase4/scenarios.json`, the scorer `cdm.report_eval` with the owner's thresholds of 2026-11-24, and a per-call log of tokens, latency and cost in `scripts/incident_report.py eval`; no eval run exists.) Eval: 20 to 30 synthetic drift scenarios with known findings, scored for correctness and groundedness, with cost and latency tracked per call.
- [ ] (Built 2026-11-25, open until a person reviews a report in it, owner step S19: `results/phase4/review_queue/`; a report counts as sent only when a person records `approved`, and an ungrounded one cannot be approved. One report is queued.) Reports land in a human review queue before they count as sent.

**Done when** the eval passes a threshold you set in advance and every report traces back to rows in the drift table.

## Phase 5: Forward deployed packaging (a few evenings)

This phase makes the project easy for someone else to pick up and run, which is the core forward deployed skill.

- [x] (Done 2026-11-18, backlog item 21: with the champion bundle, 50 PAD-UFES-20 photos tripped the alarm against 50 test-split images, `results/phase3/compose_demo/champion_2026-11-18.json`.) One-command demo (`docker compose up`) with a sample batch that trips the drift alarm.
- [ ] (Written 2026-11-25: `docs/runbook.md`, D1 to D8; open until it is followed on a reviewed incident, backlog item 8.) Runbook in 8D steps: containment when the alarm fires, who reviews the report, root cause, retraining as the permanent fix, and the check that prevents a repeat.
- [x] (Done 2026-11-11, backlog item 9: generated from committed evidence by `scripts/build_docs.py`, checked in CI.) docs/model-card.md in CHAI Applied Model Card v0.2 format (mc-schema v0.2), covering all 9 HTI-1 predictive DSI source-attribute categories (§170.315(b)(11)) and HTI-1's risk areas (validity, reliability, robustness, fairness, intelligibility, safety, security, privacy), with internal performance on the client test set and external performance on Buenos Aires and PAD-UFES-20; plus the data card.
- [x] (Done 2026-11-11, backlog item 9: one page, generated from committed evidence.) docs/change-control-plan.md in the FDA PCCP structure, mapped to FDA's final guidance "Marketing Submission Recommendations for a Predetermined Change Control Plan for Artificial Intelligence-Enabled Device Software Functions" (December 2024; Federal Register notice of availability, December 4, 2024): the description of modifications (which retraining triggers are allowed), the modification protocol (data, retraining, the champion/challenger test from Phase 3, update and rollback), and the impact assessment. Labelled as a portfolio exercise, not a regulatory submission.
- [x] (Built: `docs/standards-alignment.md` maps GMLP's 10 principles, TRIPOD+AI's 27 items and IMDRF's three pillars to evidence or a stated gap.) docs/standards-alignment.md: GMLP's 10 guiding principles, TRIPOD+AI's 27 items and the IMDRF three evidence pillars, each mapped to repo evidence or a stated gap.
- [x] (Checked 2026-11-25: the model card, the change-control plan and the standards-alignment document each say it.) Every standards document states "structured after, not compliant with" and that the model is not for clinical use. The three documents are drafted after Phase 2's analyses, with serving, monitoring and audit sections marked as stated gaps until Phase 5.
- [x] (Done: "Results at a glance" first (#121), real and staged drift labelled, links to `docs/silent-failures.md` and `docs/BUILT_VS_PLANNED.md`.) README in the reckoner style: results table first, real vs staged drift labeled, a silent-failures list, and a built vs planned page.
- [x] (Dropped by the owner, 2026-12-03.) Optional: a 3-minute demo recording.

## Phase 6: CMS readmission drift (Later, about 1 week)

**Later, not required for done (owner, 2026-12-05; moved to Later on 2026-12-03).** The project
is not waiting on this phase; it is listed under "Later" in `docs/BACKLOG.md`. (Until 2026-12-05
this line said the project was done only when Phase 6's "Done when" was met.)

**Deferred (owner decision, 2026-10-23):** no monthly history of the CMS data exists yet; see the decisions log. Nothing here is built.

The drift monitor is built to work with any model, and a second model on real monthly CMS data ties the project to your healthcare data background.

- [ ] Train a small readmission model on the CMS hospital quality data your governed agent already refreshes monthly, using its Type 2 history table.
- [ ] Point the same drift job at it: feature drift each month, and performance once the next refresh arrives.
- [ ] Show both models side by side in the Streamlit app.

**Done when** one monthly run scores drift for both models and the README explains what each one shows.

**Left out on purpose:** Kubernetes (Databricks and Render already cover deployment, and a free managed cluster is hard to find), and NER or de-identification (a separate project).

## What each lane gets

Each phase unlocks a claim you can put on a resume and defend in an interview. The numbers stay blank until the runs produce them.

| Lane | Unlocked by | Claim once done |
| --- | --- | --- |
| Data engineering | Phase 1 | Built a medallion image lakehouse with lesion-level, leak-free splits and write-audit-publish gates, published to Databricks Delta |
| ML | Phases 0 and 2 | Trained EfficientNet (B0 or B3, chosen on validation) on HAM10000 and ISIC and federated it across sites with Flower, comparing 4 OOD detectors on a real site shift, with results by skin type (AUROC to fill in) |
| MLOps | Phase 3 | Served the model with PyTorch on CPU behind FastAPI (ONNX Runtime was tried and failed parity), with a validated abstain threshold, a monthly drift job, and a CI accuracy gate |
| LLMOps and applied AI | Phase 4 | Generated grounded drift incident reports from an LLM, scored on a scenario eval with cost and latency tracked |
| Forward deployed | Phases 3 and 5 | Shipped a one-command demo and runbook a clinical ops team could operate |
| Healthcare data | Phase 6 (Later, not built; no claim) | Would point the same drift monitor at a CMS readmission model on monthly public hospital data, with feature drift each month and performance checked once the next refresh arrives |

## Decisions log

Owner decisions that change scope, cost or process, newest first.

- **2026-12-05: decided by the owner**
  - **Phase 6 is Later, not required for done.** The Phase 6 section no longer says the project
    is done only when Phase 6's "Done when" is met. The 2026-10-23 entry below ("the project is
    not done until it is met") is superseded.
  - **Backlog items 12 (a live endpoint) and 20 (drift results through the governed agent) are
    won't do.** They stay unticked in `docs/BACKLOG.md` as a record.

- **2026-11-24: decided by the owner**
  - **PR #50's eval thresholds:** "use your proposed thresholds" (27 of 30 scenarios pass and no
    scored run has an ungrounded number; inconclusive if more than 3 scenarios lack 2 scored
    runs because of outages). Claude merges #50 under the standing rule.
  - **Champion vs challenger GPU run on Databricks Free Edition approved** (items 2 and 3):
    Claude prepares it and writes the deploy and run steps in `docs/OWNER_STEPS.md`; the owner
    runs them from the laptop.
  - **Dependabot #125 and #138** merge under the standing rule if CI is green and a review
    finds nothing blocking.
  - **Item 12 (live endpoint) is skipped for now.**

- **2026-11-18: decided by the owner** (security alerts, directive 20)
  - **Fix the Critical uv alert and the four cryptography alerts through the lockfile, and
    dismiss none.** How (Claude's choice, 2026-11-19): the only lockfile fix found was moving
    `flwr` from 1.39.0 to 1.43.0 (the `federated` extra), which allows cryptography 50.x and
    uv 0.13.x and keeps the same fastapi, uvicorn and starlette pins. The federated tests pass
    on 1.43.0. The committed federated results were produced with 1.39.0; a rerun would use
    1.43.0.
  - **PR #50 and Dependabot #138** wait until after 26 November.

- **2026-11-16: decided by the owner** (deadline Thursday 26 November; cut-line items 1, 6, 21)
  - **Item 1 closes on the 20 November rehearsal alone.** The scheduled rehearsal of the monthly
    job (`databricks/monthly_drift_rehearsal_job.json`, 06:00 UTC on 20 November) is enough to
    tick item 1 if it meets the updated "Done when" in `docs/BACKLOG.md`. The watchdog (its
    service principal, secrets and first run: owner steps S2 to S4) waits until after
    Thanksgiving, and is not part of item 1's "Done when".
  - **Owner steps by 18 November:** the champion bundle as a release asset (S1) and the
    rehearsal deploy (S11).
  - **PR #50** waits until after 26 November.
- **2026-11-11: decided by the owner** (overnight instructions)
  - **Merging:** Claude merges PRs itself, including ones marked "owner merges", once CI is green
    on the final commit and a fresh review by a separate agent that did not write the change finds
    nothing blocking. The owner is still asked first, in chat, for anything that spends money, GPU
    runs, release tags, Databricks deploys, deleting data, and any change to
    `.claude/settings.json` or other permission settings (those PRs are opened and left).
    Replaces the 2026-11-10 rule in `docs/BACKLOG.md`. CLAUDE.md records the same rule.
  - **uv approved** for backlog item 26 (locked, hashed Python installs).
  - **Repository security settings on (owner):** branch protection on `main` (required checks
    `quality`, `image` and both CodeQL `analyze` jobs), private vulnerability reporting,
    Dependabot security updates (grouped) and malware alerts.

- **2026-11-03: decided by the owner** (on the cloud-session plan,
  `docs/plan-2026-11-phases-3-to-5.md`, PR #47)
  - **Phase 3 "Done when" amended:** the API is built and smoke-tested in Docker CI, and the
    public deploy is blocked by free hosting limits (2026-10-23 entries). The live-URL condition
    is removed. The other two conditions (one green scheduled drift run, CI blocks a regression)
    stay.
  - **Serving-setup check closed as superseded:** the shipped bundle fits each seed's detector
    on CPU features, so a GPU-fit detector on CPU features is not the served setup.
  - **Gram backup detector dropped:** a CPU refit missed the GPU fit's normalizer by up to 11.8%
    in Phase 2 (tolerance 0.1%).
  - **Phase 4 LLM:** Gemini free tier. The key (`GEMINI_API_KEY`) comes from a Google project
    with no billing account, stored as a secret in a GitHub Environment that needs the owner's
    approval to run. Live calls only through a manual workflow with a spend cap, and CI replays
    recorded responses with no keys (owner's instruction, 2026-11-03).
  - **Phase 4 reports run from committed drift rows** in a manual GitHub workflow, not inside the
    Databricks job, so no LLM key goes into Databricks.
  - **Demo weights (Phase 5):** published as a GitHub release asset; the demo checks its SHA-256.
  - **Databricks access from the cloud:** a service principal first; if Free Edition does not
    allow it, a personal access token with a 7-day lifetime. Either one is a GitHub Environment
    secret with the owner as required reviewer, used only by `workflow_dispatch` workflows.
  - **Standing rule (owner's instruction, 2026-11-03):** no Databricks run and no live LLM call
    without the owner's approval for that run.
  - **Branches:** `phase3/retraining` (its fixes are on main as 684d7ea) and the other branches
    fully merged into main are approved for deletion (27 branches, each checked: no commit
    missing from main). The cloud session could not delete them (its git proxy refused); the
    owner deletes them.
  - **STATUS.md** is cut to a pointer to the README status and `docs/BUILT_VS_PLANNED.md`.

- **2026-10-23 (afternoon): decided by the owner**
  - **Public API: weights approved for public release, but the free deploy is blocked.** Hugging Face returned 402 Payment Required for both a Docker and a Gradio Space ("hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription").
    No Space was created. The owner declined to pay and declined Render (512 MiB free tier
    against a 442 MiB measured peak). The API stays built and tested in Docker CI; the README links
    the existing Streamlit cohort demo instead. The PLAN serving item stays unticked.
- **2026-10-23 (morning): decided by the owner**
  - **Phase 6 (CMS readmission drift) is deferred.** Reason: the only CMS table in the workspace
    is `workspace.gold.gold_hospital_profile`, a single 748-row snapshot with no history, so there
    is no monthly series to train a readmission model on or to monitor for drift. Neither option in
    the overnight entry below is chosen yet. Phase 6 stays in the plan, and the project is not done until it is met. (Superseded 2026-12-05: Phase 6 is Later.)
  - **Public API deploy is on hold** pending the owner's decision on public weights (superseded by the afternoon entry).
  - **The employer name is removed** from `docs/FOR_REVIEWERS.md`; it now names clinical research
    informatics and AI engineering roles in general.
- **2026-10-23 (overnight): proposed (decided in the morning entry above: Phase 6 deferred)**
  - **Phase 6 data source.** Phase 6 assumes the governed agent's Type 2 history table of CMS
    hospital data. A read-only check of the workspace found only
    `workspace.gold.gold_hospital_profile` (748 rows, one snapshot, no history), so there is no
    monthly series to train on or monitor. Options: (a) build the history from CMS's public
    archived quarterly releases of the hospital quality data (free downloads; a few quarters
    give a short series), or (b) connect the governed agent's history table once it exists.
    Nothing is built until the owner chooses.

- **2026-10-22 (late night)**
  - **Serving runtime:** PyTorch on CPU. ONNX was attempted and failed parity under the amended
    rule (gaps 3 to 7x PyTorch's own batch-size noise; root cause unknown, see below). No more
    ONNX work; the ONNX item is closed as attempted, not done.
  - **Public API deploy:** approved on a free tier only: Render's free tier, or Hugging Face
    Spaces (free CPU) if Render's memory cannot fit PyTorch. Conditions: uploaded images are never
    stored or logged (only counts and timing); a visible "research demo, not for medical use"
    notice; the non-commercial license terms and attribution; rate limiting. Built and tested
    locally in Docker first; any login step goes to the owner.
  - **Order after that:** monthly drift job, audit table and end-to-end lineage, per-skin-type
    alerts, retraining loop with the CI accuracy gate.
  - **Audit table and the public API:** the owner's condition (only counts and timing from
    uploads) overrides the plan's per-prediction API audit record (input SHA-256, label,
    probabilities). The audit table holds every prediction of the monthly job; the API contributes
    counts and timing only.
- **2026-10-22 (night)**
  - **Phase 3 ONNX parity, first run failed (job run 436369232677286).** It ran out of memory
    (all 512 parity images in one batch) and wrote no results file. Before that, its job log
    (not a committed file) showed seed 0 outside `results/phase3/onnx/spec.json`'s absolute
    tolerances. An uncommitted local check then found PyTorch differing from itself between
    batch sizes, so 1e-3 was below PyTorch's own noise; the committed measurement of that noise
    is `results/phase3/onnx/noise.json`. Owner's decision, option (a): measure PyTorch's batch-size noise on the
    same 512 validation images first, commit an amended spec quoting it (`spec_v2.json`): an
    ONNX gap of at most 2x that noise, and a top-class disagreement only where PyTorch also
    disagrees with itself or the top two classes are within 0.01; then run the parity check once.
  - **That parity run failed (job run 885785618939922, `results/phase3/onnx/results.json`).**
    ONNX Runtime's gaps were about 3 to 7 times PyTorch's own noise (largest logit gap 0.18 to
    0.26 against 2x noise of 0.12 to 0.14), and the top class moved on 1 to 4 images per
    seed, and 3 for the ensemble, where PyTorch is stable. ONNX Runtime was faster (median 43
    to 57 ms per seed against 92 to 93 ms, one image, 4 CPUs). Not rerun. **The root cause is
    unknown:** both PyTorch's own noise (about 1% on features) and the ONNX gap (2 to 5%) are far
    above usual float32 differences, so this is not shown to be a property of ONNX. Not
    recorded: the CPU model, PyTorch's float32 matmul precision setting, ONNX Runtime's thread
    count; the noise and parity jobs may have run on different hardware. The ONNX item stays
    open; how to serve is the owner's call.
- **2026-10-22 (evening)**
  - **Phase E feature set:** PLAN said the EfficientNet penultimate embeddings were "already in
    `gold_embeddings`"; that table holds ImageNet-pretrained B0 features, not the shipped
    model's, and Phase E ran on them (disclosed in its README section) before this was raised.
    Owner's decision, option (b): PR #28 merged as is, with the disclosure; a follow-up extracts
    the shipped model's own features on Databricks GPU (within the 2-hour cap) and scores them
    as a new variant pair under its own spec and a separate single test look.
  - **G5 note selection widened before any labelling:** MTSamples has 29 Dermatology notes and 1
    skin-pathology note, too few for the 50-note scoring minimum. Notes from any specialty that
    name a skin-lesion diagnosis, a skin biopsy or a skin lesion are now included, aiming for 60
    to 80 scoring notes, and the development share is 10% of each selection group. Rules and
    counts: `results/research/g5_extraction/selection_spec.json`.
- **2026-10-22 (later)**
  - **Phase B embeddings table:** approved: BiomedCLIP embeddings stay in their own table, `workspace.cdm.gold_vlm_embeddings`, not appended to `gold_embeddings` (which the Phase 1 gold task overwrites on every run).
  - **Phase B test look:** not rerun on the laptop as it was (the first attempt was stopped for low system memory before it wrote its started lock, which that code wrote before scoring any test image; no metric was computed or seen). It was first made crash-safe (results saved before the lock is written) and checked by a dry run on validation, and it runs as a Databricks serverless CPU job. Nothing the committed spec chose changed.
- **2026-10-22**
  - **Phase F:** approved. governed-clinical-agent reaches the OMOP tables only through the G2 cohort service (library phenotypes run autonomously; new definitions wait for a human approval by hash), replacing the first plan's fixed SQL templates. See [docs/cohort_contract.md](docs/cohort_contract.md).
  - **Haiku:** allowed for G5 and evals, capped at $5 in total across the project. No other paid keys. CLAUDE.md updated to match.
  - **Phase B GPU:** approved, capped at 2 hours of Databricks serverless GPU time in total. Stop and report if it would go over.
  - **History rewrite:** approved once. Old concept-map notes that quoted SNOMED wording and the email address in `databricks/*_job.json` were removed from all history with `git filter-repo`; commit author emails moved to the GitHub noreply address; `main` was force-pushed once and the merged feature branches deleted. The pre-rewrite history is kept only in a local backup (a tag and a bundle on the owner's machine, never pushed). Job files now hold `{{DATABRICKS_USER}}`, filled by `scripts/deploy_databricks.py --job`.
  - **Project board:** made public.
  - **Streamlit demo (G6):** public deployment approved: counts only, source labels and concept IDs only, no SNOMED names, attribution shown.
  - **Release and Zenodo DOI:** made 2026-10-23 on the owner's approval (v1.0.0 on `main` at cf2ebcd; DOI 10.5281/zenodo.23600426). It followed the owner's own phenotype decisions, recorded the same day; Claude Code records no approvals in the owner's name.

## Open questions

- [x] (Answered in Phase 1: the images reach the lakehouse from the ISIC Archive's public bucket and API, `docs/DATA_CARD.md`, `src/cdm/sources.py`; backlog item 1's serverless probe also downloaded from `isic-archive.s3.amazonaws.com`, `results/phase3/scheduler_probe/runs.json`.) Test in week 1 whether Databricks Free Edition can read the public ISIC S3 bucket, since custom storage locations are not supported.
- [x] (Dropped by the owner, 2026-12-03. Not checked, and not needed so far: jobs deploy through `scripts/deploy_databricks.py`, and data quality runs as pipeline expectations and gates.) Check whether Free Edition includes Asset Bundles and data quality monitoring before planning around them.
- [x] (Dropped by the owner, 2026-12-03. Not answered: the replay draws its months by a seeded schedule, `cdm.monitor.draw_schedule`, and the live check only counts public images, 553,019 throughout the replay, so no new image arrived while it ran.) Find out whether ISIC images carry an upload date to sort by, and how often new data actually arrives.
- [x] (Moot: the work started in October 2026.) When does this start? The CM study targets Oct 2 and reckoner's first scheduled run is Oct 1.
- [x] Purdue's policy allows this coursework in a public repo (confirmed Sep 27).
- [x] (Settled: every image's license is recorded and gated to CC-0, CC-BY or CC-BY-NC, with attribution kept per row, `docs/DATA_CARD.md`.) Free Edition and CC-BY-NC images are both non-commercial only, which fits a portfolio. Attribution is required for CC-BY images.
