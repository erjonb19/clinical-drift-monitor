"""Backlog item 16: shadow scoring. The challenger scores the same monthly images the champion
scored, without serving them, and one comparison per month says how the two differ.

The comparison is between the two models' outputs on identical images (checked by each image's
SHA-256), never between months. OOD scores are not compared directly: each bundle's detector has
its own scale, so only each model's own abstain flag is compared. Accuracy is reported only when
at least ``MIN_LABELLED`` images of the month are labelled, as everywhere else in the repo, and
never on images the challenger was trained on or images of the same patients (``exclude``):
those would flatter the challenger. The agreement and flag counts cover every image, as a
shadow model in service would see them, with the excluded count reported beside them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cdm.slo import MIN_LABELLED, wilson
from cdm.splits import CLASSES

Array = NDArray[np.float64]


def _accuracy(labels: NDArray[np.int64], predicted: NDArray[np.int64]) -> float:
    """Balanced accuracy over the classes present in ``labels`` (as cdm.serving computes it)."""
    present = np.unique(labels)
    return float(np.mean([np.mean(predicted[labels == c] == c) for c in present]))


def compare(
    champion: Mapping[str, Any],
    challenger: Mapping[str, Any],
    labels: Sequence[str | None] | None = None,
    exclude: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """One month's comparison. Each side holds, per image in the same order: ``input_sha256``,
    ``probs`` (n x classes), ``abstain`` and ``refer_melanoma``. ``labels`` are class names, or
    None where an image's label has not arrived. ``exclude`` marks images left out of the
    labelled block (the challenger's training images and their patients). Refuses unless both
    sides saw the same images in the same order."""
    if list(champion["input_sha256"]) != list(challenger["input_sha256"]):
        raise ValueError("the champion and the challenger did not score the same images")
    n = len(champion["input_sha256"])
    if n == 0:
        raise ValueError("no images to compare")
    p_a, p_b = np.asarray(champion["probs"], float), np.asarray(challenger["probs"], float)
    if p_a.shape != (n, len(CLASSES)) or p_b.shape != (n, len(CLASSES)):
        raise ValueError(f"probabilities must be {n} x {len(CLASSES)}")
    top_a, top_b = p_a.argmax(1), p_b.argmax(1)
    mel = CLASSES.index("mel")
    skip = [False] * n if exclude is None else [bool(x) for x in exclude]
    if len(skip) != n:
        raise ValueError("exclude must mark every image")
    out: dict[str, Any] = {"images": n, "challenger_trained_on_or_same_patient": sum(skip)}
    same = int((top_a == top_b).sum())
    out["same_top_class"] = {"count": same, "share": same / n, "wilson_95": list(wilson(same, n))}
    out["mean_abs_melanoma_probability_change"] = float(np.mean(np.abs(p_b[:, mel] - p_a[:, mel])))
    for key in ("refer_melanoma", "abstain"):
        a = np.asarray(champion[key], bool)
        b = np.asarray(challenger[key], bool)
        out[key] = {
            "champion": int(a.sum()),
            "challenger": int(b.sum()),
            "challenger_only": int((b & ~a).sum()),
            "champion_only": int((a & ~b).sum()),
        }
    out["top_class_counts"] = {
        side: {c: int((top == k).sum()) for k, c in enumerate(CLASSES)}
        for side, top in (("champion", top_a), ("challenger", top_b))
    }
    lab = list(labels) if labels is not None else []
    known = [k for k, label in enumerate(lab) if label is not None and not skip[k]]
    acc: dict[str, Any] = {"labelled": len(known), "left_out_as_training": sum(skip)}
    if len(known) < MIN_LABELLED:
        acc["status"] = f"fewer than {MIN_LABELLED} labelled images"
    else:
        y = np.asarray([CLASSES.index(str(lab[k])) for k in known], dtype=np.int64)
        idx = np.asarray(known)
        acc["balanced_accuracy"] = {
            "champion": _accuracy(y, top_a[idx]),
            "challenger": _accuracy(y, top_b[idx]),
        }
        is_mel = y == mel
        acc["melanomas"] = int(is_mel.sum())
        for side, flags in (("champion", champion), ("challenger", challenger)):
            refer = np.asarray(flags["refer_melanoma"], bool)[idx]
            acc[f"{side}_melanomas_referred"] = int((refer & is_mel).sum())
    out["labelled"] = acc
    return out
