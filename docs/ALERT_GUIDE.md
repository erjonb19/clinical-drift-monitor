# What to do when you get a drift alert

One page for the person who receives the alert. You do not need to read code. This is a
research prototype on public images, **not for clinical use**: an alert never changes care.

## What is monitored

Once a month a Databricks job takes that month's skin-lesion photos and checks four things:

1. **Do the photos look like the ones the model learned from?** Each photo gets an "unusualness"
   score; the month's scores are compared with a fixed reference set.
2. **Is any skin-type group shifting?** The same check per skin type, when a group has at least
   100 photos that month.
3. **Is the model still meeting its targets?** Catching melanomas (at least 90% referred, once
   100 melanomas with known diagnoses are available), overall accuracy (at least 0.55, once
   diagnoses arrive), and how often it says "I am not sure" (at most 15% of photos).
4. **Are the photos usable?** Unreadable, too small, oddly shaped or duplicate photos are set
   aside and counted; more than 10% set aside in a month raises an alert.

## What the alert looks like

An email from Databricks saying the monthly job **failed**, with a message that starts
**"ALERT (not a job error)"** and lists each month and what it broke. A real one, from the
4 December 2026 rehearsal, began "ALERT (not a job error), month 8: drift alert (skin type II) |
month 9: target broken: melanoma_referral_sensitivity; ..."
([`run_s15.json`](../results/phase3/rehearsal/run_s15.json)). The job saved all its results
before sending it. A failure **without** that phrase is a real job error: tell the owner.

## What an alert means

The photos or the model's behaviour changed enough to need a person's look. It does **not** say
why. The usual cause is a new hospital or camera in the month's photos, not a change in patients.

## What to do

1. **Do not change anything yourself.** The model keeps flagging uncertain photos for a person
   to read; that is always on.
2. **Hold:** no new model version is promoted while the alert is open.
3. **Tell the owner** the month and the words after "ALERT", and forward the email.
4. The owner follows the runbook ([docs/runbook.md](runbook.md)) and writes an incident report,
   which a person must approve before it counts as sent.

## Limits (what this alert cannot tell you)

- It sees a change, not its cause, and not whether patients were harmed.
- Skin type is recorded only at two of the six hospitals, so a skin-type alert so far points to
  the hospital, not to skin type.
- The melanoma and accuracy targets need diagnoses, which arrive later; until then they read
  "insufficient data".
- The alert path has run once, in a rehearsal (4 December 2026); whether its email arrived is
  not yet confirmed, and the scheduled job runs it only after its next redeploy.
- If the job never starts, no email is sent. A separate check for that is built but not yet
  switched on (owner steps S2 to S4).
- The months so far are a **replay** of real photos in an order chosen by us, not live
  patients.

## Words used

- **Drift:** this month's photos differ from the ones the model learned from.
- **Unusualness score (OOD score):** how unlike the training photos one photo looks.
- **KS test and PSI:** two standard ways to measure how far two sets of scores differ; an
  alert needs both to agree.
- **Abstain:** the model says "I am not sure" and a person reads the photo instead.
- **Sensitivity:** the share of melanomas the model sends on for review.
- **Balanced accuracy:** accuracy averaged over the diagnoses, so rare ones count equally.
- **Champion / challenger:** the model in use, and a retrained one that must beat it first.
- **Quarantined:** a photo set aside before scoring, with the reason recorded.
