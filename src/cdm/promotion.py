"""Backlog item 17: the retraining pipeline's two pure decisions (docs/specs/
item17-retraining-pipeline.md, approved by the owner on 2026-11-09).

- ``trigger_check``: the pipeline trains only when a month is in alert **and** that month's
  labels have arrived, so the challenger can learn from labelled images of the shifted month.
- ``verify_promotion``: the hand-run ``promote_challenger`` job is the human approval. It moves
  the ``champion`` alias only to a registered version whose decision file the owner names by
  SHA-256, whose rule said promote, and whose serving bundle was built and checked.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cdm.serving import balanced_accuracy
from cdm.slo import BROKEN, INSUFFICIENT, MET, MIN_LABELLED, wilson
from cdm.splits import CLASSES


class PromotionRefused(ValueError):
    """The promotion is not allowed; the message says why."""


def month_in_alert(record: Mapping[str, Any]) -> bool:
    """The monthly table's alert: the overall drift alert or any skin-type alert."""
    drift = record.get("drift") or {}
    by_type = record.get("by_skin_type") or {}
    return bool(drift.get("alert")) or any(v.get("alert") for v in by_type.values())


def has_new_site_images(record: Mapping[str, Any]) -> bool:
    """The month scored Buenos Aires images: the only new site with labelled images the
    retraining (``retrain.py``) can train on and hold out by patient."""
    return int((record.get("by_source") or {}).get("buenos_aires", 0)) > 0


def trigger_check(
    records: Sequence[Mapping[str, Any]],
    decided: Iterable[int] = (),
    eligible: Callable[[Mapping[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """``records`` are the monthly job's month records (the summary JSON), any order. A month
    triggers when it alerted and a later record reports its delayed accuracy from at least
    ``MIN_LABELLED`` labelled images. ``decided`` are months an earlier retraining already
    answered (their ``trigger_months`` in ``gold_model_decisions``): they never trigger again,
    so a scheduled pipeline does not retrain every month on the same old alert. ``eligible``
    (item 17's job passes ``has_new_site_images``) limits which alerted months count, so the job
    never hands the training task a month it would refuse."""
    done = {int(m) for m in decided}
    labelled = {
        int(d["month"])
        for r in records
        if (d := r.get("delayed_accuracy_of_month")) and int(d.get("labelled", 0)) >= MIN_LABELLED
    }
    alerted = sorted(
        int(r["month"]) for r in records if month_in_alert(r) and (eligible is None or eligible(r))
    )
    ready = [m for m in alerted if m in labelled and m not in done]
    if ready:
        return {"status": "trigger", "months": ready}
    waiting = [m for m in alerted if m not in labelled]
    answered = [m for m in alerted if m in labelled and m in done]
    parts = []
    if waiting:
        parts.append(f"months {waiting} alerted but their labels have not arrived")
    if answered:
        parts.append(f"months {answered} alerted and were already answered by a retraining")
    none = "no month in alert" if eligible is None else "no eligible month in alert"
    return {"status": "no_trigger", "reason": "; ".join(parts) or none}


def held_out_targets(
    labels: NDArray[np.int64],
    probs: NDArray[np.float64],
    refer_threshold: float,
    slo: Mapping[str, Any],
) -> dict[str, Any]:
    """Item 4's model targets (``config/slo.json``) on one model's held-out predictions, for the
    retraining decision. Reported beside the promotion rule, not part of it: the rule in
    ``results/phase3/retrain/spec.json`` was fixed before any run, and adding a gate is the
    owner's call. Melanoma referral sensitivity uses the same referral threshold for every
    model, with its Wilson interval; balanced accuracy is the held-out set's. The abstain share
    needs the model's OOD detector, which the training task does not fit, so it is not measured
    here."""
    targets = slo["targets"]
    mel = targets["melanoma_referral_sensitivity"]
    is_mel = labels == CLASSES.index("mel")
    referred = probs[:, CLASSES.index("mel")] >= refer_threshold
    n_mel, hits = int(is_mel.sum()), int((referred & is_mel).sum())
    sens: dict[str, Any] = {"melanomas": n_mel, "referred": hits, "target": mel["value"]}
    if n_mel < int(mel["min_melanoma_images"]):
        sens["status"] = INSUFFICIENT
    else:
        sens["sensitivity"] = hits / n_mel
        sens["wilson_95"] = list(wilson(hits, n_mel))
        sens["status"] = MET if hits / n_mel >= float(mel["value"]) else BROKEN
    bacc_target = targets["delayed_balanced_accuracy"]["value"]
    bacc: dict[str, Any] = {"images": int(len(labels)), "target": bacc_target}
    value = balanced_accuracy(labels, probs.argmax(1)) if len(labels) >= MIN_LABELLED else None
    if value is None:
        bacc["status"] = INSUFFICIENT
    else:
        bacc["value"] = value
        bacc["status"] = MET if value >= float(bacc_target) else BROKEN
    return {
        "melanoma_referral_sensitivity": sens,
        "balanced_accuracy": bacc,
        "abstain_share": {"status": "not_measured", "reason": "no OOD detector in this task"},
        "refer_threshold": refer_threshold,
    }


def verify_promotion(
    decision_bytes: bytes, expected_sha256: str, version_tags: Mapping[str, str]
) -> dict[str, Any]:
    """Refuse unless the decision file is the one the owner named, its rule promoted, and the
    registry version was registered from that same decision with a checked serving bundle."""
    got = hashlib.sha256(decision_bytes).hexdigest()
    if got != expected_sha256.lower():
        raise PromotionRefused(f"the decision file's SHA-256 is {got}, not the one given")
    decision: dict[str, Any] = json.loads(decision_bytes)
    if decision.get("promoted") is not True:
        raise PromotionRefused("the decision file says the rule did not promote")
    if version_tags.get("decision_sha256") != got:
        raise PromotionRefused("this registry version was not registered from that decision")
    if not version_tags.get("serving_bundle_sha256"):
        raise PromotionRefused("this registry version has no checked serving bundle")
    return decision
