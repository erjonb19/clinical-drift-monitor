# Brief: an incremental load with a watermark, a lookback window and a MERGE

Backlog item 51. **You write the code; this brief has no solution in it.** When you send your
code and grain sentences, Claude reviews them with "why" questions and does not fix the code.

## Why this exercise

Every table in this project is rebuilt whole or appended to, and nothing uses MERGE (checked
2026-12-04: no `MERGE INTO` in `src/`, `databricks/`, `pipelines/` or `scripts/`). The monthly
job guards against loading a month twice by refusing it
(`databricks/notebooks/monthly_drift.py`, "month N is already in ..."). That works for whole
months but not for a row that arrives late. Incremental loading with late data is a core data
engineering skill, and this repo has a real place for it.

## The goal

Load new rows from a bronze table into a silver table **incrementally**:

1. **Watermark:** each run reads only bronze rows newer than the last value the previous run
   recorded, and records the new value only after the load succeeds.
2. **Lookback window:** each run also re-reads a fixed window before the watermark (you choose
   its size and say why), so a row that landed late, with a timestamp already behind the
   watermark, is still picked up.
3. **MERGE:** rows are upserted into silver on its key, so re-reading the lookback window never
   duplicates a row, and a corrected row replaces the old one.
4. **Idempotent:** running the same load twice in a row changes nothing the second time.

Use this project's shape: bronze is `bronze_metadata` (appended per ingest run) and silver is
`silver_metadata` (one row per image). Today silver is a materialized view that rebuilds from all
of bronze; your version is the incremental alternative.

## Where it runs

Locally first, on **DuckDB with synthetic rows** that you make up: no real data, no Databricks,
no network. DuckDB is already a locked dependency (the `cohort` extra:
`uv sync --extra cohort`). DuckDB supports `MERGE INTO` (version 1.4 and later), so the same SQL
idea carries to Delta on Databricks later. Moving it to Databricks is not part of this item.

Put your code in `src/cdm/incremental.py` and your test in `tests/test_incremental.py`.

## Done when

`python -m pytest -q tests/test_incremental.py` passes, and the test shows all of these on
synthetic rows:

1. A first load of N rows gives N silver rows and records a watermark.
2. A second run with no new bronze rows changes nothing (same rows, same watermark).
3. A run with new rows adds only those rows.
4. **One late-arriving row:** a row whose timestamp is inside the lookback window but before the
   watermark is loaded on the next run.
5. A row that is later than the lookback window can cover is **not** silently lost: your code
   either loads it or reports it. Say which, and why.
6. A corrected bronze row (same key, newer ingest) replaces the silver row; it is not added
   twice.

## Hints (no solution)

- Decide the grain first; the MERGE key follows from it. Write your grain sentence below before
  any code.
- Which timestamp drives the watermark: when the event happened, or when the row landed? What
  breaks if you pick the other one?
- Where does the watermark live between runs, and what happens if the run fails after the MERGE
  but before the watermark is saved?
- When two bronze rows in the same batch share a key, MERGE fails or picks one arbitrarily.
  Which one should win, and how do you make that explicit before the MERGE?
- Test 2 (idempotent) is the one that catches most mistakes. Write it first.
- Compare with silent failure #17 (`docs/silent-failures.md`): a rerun continued from saved
  state. How does your design behave when a run is retried?

## Every table in the project

From the code on `main` (2026-12-04). "Key" is what the code enforces or relies on today; no
table has a declared primary key. **Grain** is for you to write: one sentence each, "one row
per ...". Leave a grain blank if you are not sure, and say so.

### Bronze (Lakeflow pipeline `pipelines/lakehouse.py`, streaming tables, appended)

| Table | Columns | Key today | Grain (you write) |
| --- | --- | --- | --- |
| `bronze_images` | path, modificationTime, length, content (Auto Loader binary file), isic_id, source, sha256, ingested_at | none; every file version appended; readers take the latest per (source, isic_id) by modificationTime | |
| `bronze_metadata` | isic_id, source, collection, license, attribution, image_type, pixels_x, pixels_y, isic_lesion_id, patient_id, fitzpatrick_skin_type, sex, age_approx, anatom_site_1, anatom_site_2, diagnosis_1 to 3, isic_label, url, lesion_id, label, run_id, code_version, ham_dataset, diagnosis_confirm_type, ham_localization, ham_dx_type, _file | none; appended per ingest run | |
| `bronze_manifest` | isic_id, source, path, bytes, sha256, downloaded, run_id, _file | none; appended per run | |

### Silver (materialized views, rebuilt by the pipeline)

| Table | Columns | Key today | Grain (you write) |
| --- | --- | --- | --- |
| `silver_metadata` | bronze_metadata's columns + manifest_sha256, sha256, split, client, role | (source, isic_id): latest by run_id | |
| `silver_decoded` | source, isic_id, path, sha256, image, width, height, jpeg_quant_mean, error | (source, isic_id): latest file | |
| `silver_images` | silver_decoded without error and sha256, joined to silver_metadata | (source, isic_id); the monthly job also asserts isic_id alone is unique | |
| `silver_quarantine` | silver_decoded without image, rows with an error | (source, isic_id) | |
| `silver_images_v1_snapshot` | not in the code: created by hand, only read | unknown | |
| `gate_results` | name, violations, detail | one row per gate; any violation fails the update | |

### OMOP (materialized views from `src/cdm/omop.py`)

| Table | Columns | Key today | Grain (you write) |
| --- | --- | --- | --- |
| `omop_person` | person_id, gender_concept_id, year_of_birth, month_of_birth, day_of_birth, birth_datetime, race_concept_id, ethnicity_concept_id, location_id, provider_id, care_site_id, person_source_value, gender_source_value, gender_source_concept_id, race_source_value, race_source_concept_id, ethnicity_source_value, ethnicity_source_concept_id  | person_id (a gate fails the update on duplicates) | |
| `omop_observation_period` | observation_period_id, person_id, observation_period_start_date, observation_period_end_date, period_type_concept_id  | observation_period_id (gate) | |
| `omop_condition_occurrence` | condition_occurrence_id, person_id, condition_concept_id, condition_start_date, condition_start_datetime, condition_end_date, condition_end_datetime, condition_type_concept_id, condition_status_concept_id, stop_reason, provider_id, visit_occurrence_id, visit_detail_id, condition_source_value, condition_source_concept_id, condition_status_source_value, condition_label, lesion_source_value  | condition_occurrence_id (gate) | |
| `omop_procedure_occurrence` | procedure_occurrence_id, person_id, procedure_concept_id, procedure_date, procedure_datetime, procedure_end_date, procedure_end_datetime, procedure_type_concept_id, modifier_concept_id, quantity, provider_id, visit_occurrence_id, visit_detail_id, procedure_source_value, procedure_source_concept_id, modifier_source_value  | procedure_occurrence_id (gate) | |
| `omop_image_occurrence` | image_occurrence_id, person_id, procedure_occurrence_id, visit_occurrence_id, anatomic_site_concept_id, wadors_uri, local_path, image_occurrence_date, image_study_uid, image_series_uid, modality_concept_id, image_source_value, anatomic_site_source_value, condition_occurrence_id, license, attribution  | image_occurrence_id (gate) | |
| `omop_cdm_source` | cdm_source_name, cdm_source_abbreviation, cdm_holder, source_description, source_documentation_reference, cdm_etl_reference, source_release_date, cdm_release_date, cdm_version, cdm_version_concept_id, vocabulary_version  | none | |
| `omop_concept` | concept_id, concept_name, domain_id, vocabulary_id, concept_class_id, standard_concept, concept_code, valid_start_date, valid_end_date, invalid_reason  | concept_id (gate) | |
| `omop_profile` | table_name, column_name, rows, nulls | none | |
| `omop_gate_results` | name, violations, detail | one row per gate | |

### Gold

| Table | Written by, how | Columns | Key today | Grain (you write) |
| --- | --- | --- | --- | --- |
| `gold_prediction_audit` | `monthly_drift.py`, append | request_id, month, isic_id, model_version, bundle_manifest_sha256, input_sha256, label (the predicted class, not the diagnosis), p_akiec, p_bcc, p_bkl, p_df, p_mel, p_nv, p_vasc, ood_score, abstain, refer_melanoma, scored_utc | none on the table; a month is written only if it is not yet in `gold_drift_monthly` | |
| `gold_drift_monthly` | `monthly_drift.py`, append | month, run_utc, alert, live_count, summary (JSON), audit_rows, baseline_rows | month (the run refuses a month already there) | |
| `gold_drift_baseline` | `monthly_drift.py`, append once per bundle | bundle_version, isic_id, ood_score | (bundle_version, isic_id) in effect; not enforced | |
| `rehearsal_drift_monthly`, `rehearsal_prediction_audit`, `rehearsal_drift_baseline` | the same notebook with `tables=rehearsal` | as the three gold tables above | as above | |
| `gold_melanoma_backfill` | `melanoma_backfill.py`, written once (fails if it exists) | month, labelled, melanoma_images, melanoma_referred, melanoma_correct, balanced_accuracy, audit_rows, check, bundle_version, code_version, job_run, built_utc | month (checked in code) | |
| `gold_model_decisions` | `retrain.py` and `promote_challenger.py`, append | decided_utc, job_run, promoted, held_out_gain_points, client_val_change_points, record (JSON) | none | |
| `gold_review_worksheet` | `review_worksheet.py`, overwrite | isic_id, client, label, reason, predicted, p_true, p_predicted, ood_score, randomization_spearman, seed_agreement_spearman, flagged_not_interpreted, license, attribution, source, overlay_path, reviewer_notes, code_version, job_run_id, and others | (source, isic_id) (one-to-one merge in pandas) | |
| `gold_embeddings` | `src/cdm/gold.py`, overwrite | isic_id, source, split, label, fitzpatrick_skin_type, model_version, features | none | |
| `gold_vlm_embeddings` | `vlm_embed.py`, overwrite | isic_id, source, features, model_version | none | |
| `gold_scores` | `src/cdm/gold.py`, overwrite | isic_id, source, split, label, fitzpatrick_skin_type, mahalanobis, model_version | none | |
| `gold_baseline` | `src/cdm/gold.py`, overwrite | split, n, one quantile column per value, model_version | one row per split | |
| `gold_feature_stats` | `src/cdm/gold.py`, overwrite | source, skin_type, n, mean_feature_norm, mahalanobis_median, mahalanobis_q95, model_version | one row per (source, skin type), plus an "all" row per source | |
| `gold_job_costs` | `scripts/cost_table.py`, create or replace | kind, run_key, job_id, pipeline_id, name, sku_name, dbus, list_price_usd, usage_rows, unpriced, first_usage, run_start, run_end, wall_minutes, result_state | about one row per (run_key, sku_name); not enforced | |

Not listed: the broken-demo pipeline (`databricks/job_broken.json`) keeps its own copies of the pipeline's tables, apart from these (`pipelines/lakehouse.py`, the OMOP comment). Not a table: `skin_lesion_classifier` is the registered model, and `raw` is the volume of files.
