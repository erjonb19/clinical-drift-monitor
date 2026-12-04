# Briefing facts

Facts for a spoken briefing in six beats, each with the file that proves it. **The spoken
version is yours to write and say;** this page is the evidence under it. Numbers are copied
from the committed files named; if a file changes, the file wins.

## 1. The problem

- The shipped model scores 66.46% balanced accuracy on the test split of the hospitals it
  learned from (`results/phase2/v2/test/final_test.json`).
- At two hospitals it never saw, it falls to 55.91% (Buenos Aires) and 39.40% (PAD-UFES-20,
  smartphone photos) (`results/phase2/analysis_look/results.json`).
- The predictions do not say so, and the diagnoses that would reveal it arrive months later. The
  monitor has to work without labels (`README.md`, "Alerts and model targets").

## 2. The approach

- Each image gets an out-of-distribution score: Mahalanobis distance on the model's features,
  fit on training data only, averaged over three seeds (`README.md`, "Serving bundle and
  abstain threshold"; `results/phase3/serving/spec.json`).
- Each month the score distribution is compared with a fixed validation baseline: alert when
  KS p < 0.01 and PSI >= 0.2, both fixed before the replay (`results/phase3/monthly/spec.json`).
- On the 12-month replay of real images (Databricks run 830837634650904) it alerted on every
  fully shifted month (9 to 12) and on none of months 1 to 4 (`results/phase3/monthly/`).
- Images above the 95th-percentile score (848.0) are flagged for a person instead of the model
  (`README.md`, same section).
- Data lands through a Lakeflow pipeline with gates that fail the update
  (`pipelines/lakehouse.py`); the Databricks parts run on Free Edition at $0, and the only paid
  spend in the project is $0.0265 of Claude Haiku (`docs/ARCHITECTURE.md`;
  `results/research/g5_extraction/score.json`).

## 3. The alternative rejected

- **Other detectors:** Gram, max softmax and energy were scored on the same shifts. Mahalanobis
  was shipped by a rule fixed before any result (best mean AUROC on the two real hospitals); max
  softmax scored only 54.4% AUROC at Buenos Aires (`README.md`, "Drift detection";
  `results/phase2/drift/v2/table.md`).
- **A bigger medical model:** a BiomedCLIP linear probe trails the shipped model by 15 to 16
  points (`results/research/b_vlm/results.json`).
- **Promoting the retrained model:** the challenger gained 6.23 points at the new hospital but
  lost 1.59 on the original ones (limit 1.0), so the pre-registered rule kept the champion
  (`results/phase3/challenger/decision.json`, run 166753628676131).

## 4. How I'd know I was wrong

- Specifications are committed before each evaluation runs, and test looks are locked against
  a second run (`docs/EVAL_PLAN.md`; `results/**/spec.json`).
- Every bug that reported success while wrong is written down with the check that now catches it
  (`docs/silent-failures.md`, 17 entries by 2026-12-04).
- A result that looks too good or too bad stops the work: the ECE 570 course notebook reported a
  4.1% AUROC as a result; this repo investigated it, and an AUROC below 50% now stops the work
  instead of being reported (`docs/silent-failures.md` #2).
- Splits are by lesion, and a test enforces it (`tests/test_splits.py`); patients across splits
  were caught later (`docs/silent-failures.md` #9).
- The detector's false-alarm rate on the unshifted months (months 1 to 3 of every staged
  sequence and all months of the no-shift control) is **pending** (item 15,
  `results/phase3/detector_quality/spec.json`).

## 5. Where the human sits

- An alert fails the job on purpose, and Databricks emails the owner (`README.md`, "How an alert
  reaches the owner"; `docs/ALERT_GUIDE.md`, item 49).
- The runbook says what a person checks and holds (`docs/runbook.md`, D3 containment).
- Incident reports wait in a review queue until a person approves them
  (`results/phase4/review_queue/`, owner step S19).
- A new model moves into production only by the owner's hand-run command after the rule says it
  won (`scripts/move_champion.py`; `docs/rollback.md`).
- New cohort definitions wait for a human approval by hash (`docs/cohort_contract.md`).

## 6. What is still open

- Time to detect and false-alarm rate (item 15, `.github/workflows/detector-quality.yml`, not run).
- No LLM has written an incident report or run the eval (owner step S18).
- The API is built and scanned but not deployed (`docs/BUILT_VS_PLANNED.md`).
- The monthly job is not idempotent across retries; the guard is proposed, not built
  (`docs/incidents/2026-12-04-serverless-retries.md`).
- Every month so far is a replay of real images in an order chosen by us, not live drift.

## Ten "explain it" questions

Answer these out loud without notes. The pointer says where the answer can be checked.

1. Why does the monitor compare score distributions instead of accuracy? (`README.md`, "Alerts
   and model targets")
2. Why both KS and PSI, and not one? (`results/phase3/monthly/spec.json`)
3. Why was Mahalanobis shipped when Gram scored higher at Buenos Aires? (`README.md`, "About the
   detectors")
4. Why are splits by lesion, and what did that miss? (`tests/test_splits.py`;
   `docs/silent-failures.md` #9)
5. Why did a challenger that gained six points not get promoted? (`results/phase3/challenger/decision.json`;
   the rule in `results/phase3/retrain/spec.json`)
6. What does a skin-type alert actually detect today? (`README.md`, the skin-type caveat)
7. Why does the alert fail the job instead of sending a message? (`README.md`, "How an alert
   reaches the owner")
8. What went wrong on 4 December, and why did a retry not repeat the same months?
   (`docs/incidents/2026-12-04-serverless-retries.md`)
9. How does the report checker decide a number is grounded? (`src/cdm/groundedness.py`;
   `results/phase4/eval_spec.json`)
10. What would you change first if this ran on real patients? (`docs/BUILT_VS_PLANNED.md`;
    `docs/governance.md`)
