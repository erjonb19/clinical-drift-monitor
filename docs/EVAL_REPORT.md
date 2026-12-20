# Eval report

What has been evaluated, how, and what has not. Every number links to a committed file and the
run that wrote it. A number with no committed run reads **pending** and names the run that will
produce it. Staged (synthetic) results are labelled staged and never mixed with real ones.

## 1. The incident-report writer

**How it is scored** (fixed before any LLM call; approved by the owner 2026-11-24,
[`results/phase4/eval_spec.json`](../results/phase4/eval_spec.json)):

- **Inputs:** 30 staged scenarios in six families: no drift, warning, moderate alert, strong
  alert, skin-type-only alert, and overall plus skin-type alert. Each one is made-up scores run
  through the monthly job's own drift tests
  ([`results/phase4/scenarios.json`](../results/phase4/scenarios.json)). Each scenario's correct
  findings follow from its record and the rules; none are typed by hand.
- **Groundedness:** every number in the report must match a value in its scenario record or in
  the fixed rules (thresholds, the accuracy floor, the month numbers). A run with one unmatched
  number is ungrounded. The checker is `src/cdm/groundedness.py`; `tests/test_groundedness.py`
  covers rounding, percents, numbers a model derived itself, and numbers hidden in words.
- **Correctness:** the structured findings equal the known findings on every field; every
  expected caveat is stated; an 8D report is written exactly when one is due.
- **Pass rule:** at least 27 of 30 scenarios pass, and no scored run anywhere contains an
  ungrounded number. Provider outages are kept apart from accuracy: with more than 3 scenarios
  lacking 2 scored runs, the result is *inconclusive* (exit 2), never a pass.

**Results:**

| Writer | Pass rate | Groundedness | Evidence |
| --- | --- | --- | --- |
| Gemini (the eval's model) | **pending** | **pending** | owner step S18: `python scripts/incident_report.py eval` (90 calls on the free tier), not run |
| Template writer, replay month 9 (one report, not the eval) | not scored for pass rate | 19 of 19 numbers grounded, 0 unmatched | [`results/phase4/review_queue/month_09_template.json`](../results/phase4/review_queue/month_09_template.json), waiting for human review (owner step S19) |

**Real failure examples:** none yet for the report writer, because no LLM has written a report.
The project's one real LLM failure so far was in the clinical-text extraction study below:
replies cut off at the token limit were scored as wrong answers, and the run still reported
success ([`docs/silent-failures.md`](silent-failures.md) #14). The transport now records why a
reply stopped and refuses a cut reply.

## 2. Clinical-text extraction (research Phase G5, Claude Haiku)

Scored 2026-10-23 on 67 public MTSamples notes (code 0c3d88f, 85 calls, $0.0265;
[`results/research/g5_extraction/score.json`](../results/research/g5_extraction/score.json)):

| Field | Haiku | Keyword baseline | Haiku's errors |
| --- | --- | --- | --- |
| Diagnosis | 77.6% (95% CI 67.2 to 86.6) | 50.7% | 7 made up, 5 missed, 2 wrong concept, 1 invalid |
| Body site | 76.1% (65.7 to 85.1) | 17.9% | 10 made up, 1 missed, 2 wrong concept, 2 wrong granularity, 1 invalid |
| Confirmation | 92.5% (86.5 to 98.5) | 62.7% | 3 made up, 1 missed, 1 invalid |

The largest error type is a made-up value (the note does not state it). **Caveat:** the labels
were pre-annotated by Claude and then human-reviewed
([`label_provenance.json`](../results/research/g5_extraction/label_provenance.json)), so the
agreement may be inflated by shared judgements; there is no second human labeller.

## 3. The drift detector

**On real images** (the 12-month replay, Databricks job run 830837634650904, 2026-10-23; real
images in an order we chose, not drift over time;
[`results/phase3/monthly/`](../results/phase3/monthly/)):

| Months | Images | Alert rule (KS p < 0.01 and PSI >= 0.2) |
| --- | --- | --- |
| 1 to 4 | 300 from the training hospitals | no alert (PSI 0.019 to 0.032) |
| 5 and 6 | 240 training, 60 Buenos Aires | no alert (PSI 0.059, 0.093) |
| 7 and 8 | 150 training, 150 Buenos Aires | overall: warning only (PSI 0.140, 0.137); skin type II alerts, which detect the site, not skin type |
| 9 | 300 Buenos Aires | alert (PSI 0.625) |
| 10 to 12 | 300 PAD-UFES-20 smartphone photos | alert (PSI 3.11 to 4.01) |

So it alerted on every fully shifted month and on none of the in-distribution ones. Twelve
months cannot give a false-alarm rate.

**On staged shifts** (synthetic: real in-distribution images altered in a known way; not the
replay, not live drift), from [`results/phase3/detector_quality/results.json`](../results/phase3/detector_quality/results.json), GitHub Actions run 50573124682 (code 11c0f9e,
2026-12-20), under the plan committed first in
[`spec.json`](../results/phase3/detector_quality/spec.json) (#75). 200 sequences of 12 months
per cell; the shift starts in month 4.

- **Time to detect:** a blur (sigma 1, 2 or 4 px), JPEG (quality 50, 25 or 10) or brightness
  x1.6 shift on every image was detected in all 200 sequences, in the first shifted month in at
  least 90% of them (the 90th percentile is 1 month); brightness
  x1.3 on every image in 94% (median 2 months); brightness x0.7 in 0.5%. On 10% of images almost
  nothing was detected (at most 0.5% of sequences). Resampling to 50 to 90% patients aged 75 or
  over was never detected. Every cell is in the README's table.
- **False alarms:** 0 alerts in 25,800 unshifted months (months 1 to 3 of every sequence and the
  whole no-shift control), 47 warnings. The control alone: 0 of 2,400, 95% Wilson upper bound
  0.16%. The months reuse one pool of 3,262 images, so this is not a population interval.
- **The post-replay rule** (not wired yet): 2.6% of 2,400 separately drawn unshifted months
  alarm (same pool, no shift; 95% Wilson 2.1% to 3.3%).

## 4. Not evaluated

- No LLM has written an incident report; the eval above has not run (S18).
- No human has reviewed a queued report yet (S19).
- Whether alerts reach a person reliably: one rehearsal alert (S15, 2026-12-04); whether its
  email arrived is not yet confirmed.
- Real drift over time: every month so far is a replay of real images in an order we chose.
- Clinical usefulness of anything here. A research prototype, **not for clinical use**.
