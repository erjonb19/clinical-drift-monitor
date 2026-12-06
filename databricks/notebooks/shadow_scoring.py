# Databricks notebook source
# MAGIC %md
# MAGIC # Backlog item 16: shadow scoring (CPU)
# MAGIC For each month named in `months`, the challenger bundle scores exactly the images the
# MAGIC champion scored that month (the champion's rows in `gold_prediction_audit`, matched by each
# MAGIC image's SHA-256), without serving them. The challenger's rows go to
# MAGIC `gold_prediction_audit_shadow` (the audit table's columns, with its own `model_version`),
# MAGIC kept apart from `gold_prediction_audit` so the monthly job, the melanoma backfill and the
# MAGIC retraining, which count that table's rows per month, are unchanged. One comparison per
# MAGIC month (`cdm.shadow.compare`) is written as `shadow_month_XX.json`. Both bundles are checked
# MAGIC against their evaluated results before anything is scored. A month already shadow-scored
# MAGIC for this challenger is refused, so a repeated run writes nothing twice (silent failure #17);
# MAGIC after a partial failure, rerun with only the months not yet written.
# MAGIC Item 3's challenger trained on the labelled Buenos Aires images scored in replay months
# MAGIC `train_months` (5 to 9, as `retrain.py` chose them): those images and their patients are
# MAGIC left out of each month's labelled comparison (`cdm.shadow.compare`'s `exclude`).

# COMMAND ----------

for name, default in {
    "code_version": "",
    "wheel": "",
    "wheel_sha256": "",
    "repo": "",
    "files_sha256": "{}",
    "champion_bundle": "",
    "challenger_bundle": "",
    "challenger_results": "",
    "months": "[]",
    "train_months": "[5, 6, 7, 8, 9]",
    "out": "",
    "job_run_id": "",
}.items():
    dbutils.widgets.text(name, default)

# COMMAND ----------

import hashlib
import io
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pyspark.sql import functions as F

from cdm.data import eval_transform
from cdm.serving import Service, mahalanobis
from cdm.shadow import compare
from cdm.splits import CLASSES
from cdm.train import features_and_logits

CODE = dbutils.widgets.get("code_version")
REPO = Path(dbutils.widgets.get("repo"))
OUT = Path(dbutils.widgets.get("out"))
JOB_RUN = dbutils.widgets.get("job_run_id") or "manual"
MONTHS = [int(m) for m in json.loads(dbutils.widgets.get("months"))]
assert MONTHS and len(set(MONTHS)) == len(MONTHS), f"months: {MONTHS}"
AUDIT, SHADOW = "workspace.cdm.gold_prediction_audit", "workspace.cdm.gold_prediction_audit_shadow"
assert str(OUT).startswith("/Volumes/workspace/cdm/raw/results/phase3/shadow"), f"out: {OUT}"

WHEEL_SHA = hashlib.sha256(Path(dbutils.widgets.get("wheel")).read_bytes()).hexdigest()
assert dbutils.widgets.get("wheel_sha256") == WHEEL_SHA, f"wheel sha256 {WHEEL_SHA}"
FILES = json.loads(dbutils.widgets.get("files_sha256"))
for rel in (
    "results/phase3/serving/results.json",
    "results/phase3/challenger/serving/results.json",
):
    assert rel in FILES, f"files_sha256 must cover {rel}"
for rel, digest in FILES.items():
    got = hashlib.sha256((REPO / rel).read_bytes()).hexdigest()
    assert got == digest, f"{rel}: sha256 {got}, expected {digest}"


def checked_bundle(folder: Path, results: Path) -> tuple[Service, str]:
    """The bundle, only if it is the one its evaluated results name."""
    evaluated = json.loads(results.read_text(encoding="utf-8"))
    sha = hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()
    assert sha == evaluated["bundle"]["manifest_sha256"], f"{folder} is not the evaluated bundle"
    return Service.load(folder), sha


champion, CHAMP_SHA = checked_bundle(
    Path(dbutils.widgets.get("champion_bundle")), REPO / "results/phase3/serving/results.json"
)
CHALL_RESULTS = Path(dbutils.widgets.get("challenger_results"))
assert (
    hashlib.sha256(CHALL_RESULTS.read_bytes()).hexdigest()
    == FILES["results/phase3/challenger/serving/results.json"]
), "the challenger's results on the volume are not the committed ones"
challenger, CHALL_SHA = checked_bundle(
    Path(dbutils.widgets.get("challenger_bundle")), CHALL_RESULTS
)
assert challenger.version != champion.version, "the challenger is the champion's bundle"
transform = eval_transform(224)


@torch.no_grad()
def score(service: Service, images: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    """Ensemble probabilities and OOD scores, as the API and the monthly job compute them."""
    probs, oods = [], []
    for start in range(0, len(images), 32):
        chunk = images[start : start + 32]
        x = torch.stack([transform(Image.open(io.BytesIO(b)).convert("RGB")) for b in chunk])
        p, s = [], []
        for model, arrays in zip(service.models, service.detectors, strict=True):
            f, z = features_and_logits(model, x)
            p.append(torch.softmax(z, dim=1).double().numpy())
            s.append(mahalanobis(arrays, f.double().numpy()))
        probs.append(np.mean(p, axis=0))
        oods.append(np.mean(s, axis=0))
    return np.concatenate(probs), np.concatenate(oods)


if spark.catalog.tableExists(SHADOW):
    done = (
        spark.table(SHADOW)
        .where(F.col("model_version") == challenger.version)
        .where(F.col("month").isin(MONTHS))
        .select("month")
        .distinct()
        .toPandas()["month"]
    )
    if len(done):
        raise RuntimeError(
            f"months {sorted(done)} are already shadow-scored for {challenger.version}"
        )

# COMMAND ----------

OUT.mkdir(parents=True, exist_ok=True)
silver = spark.read.table("workspace.cdm.silver_images").select("isic_id", "label", "image")

# The challenger's Buenos Aires training images, chosen as retrain.py chose them, and their
# patients (or lesions where no patient is recorded).
TRAIN_MONTHS = [int(m) for m in json.loads(dbutils.widgets.get("train_months"))]
people = (
    spark.read.table("workspace.cdm.silver_images")
    .select("isic_id", "source", "label", "patient_id", "lesion_id")
    .toPandas()
)


def person(r: pd.Series) -> str:
    """The patient, or the lesion where no patient is recorded (as retrain.py defines it)."""
    pid = r["patient_id"]
    return pid if isinstance(pid, str) and pid else f"lesion:{r['lesion_id']}"


people["person"] = people.apply(person, axis=1)
scored_for_training = set(
    spark.table(AUDIT).where(F.col("month").isin(TRAIN_MONTHS)).toPandas()["isic_id"]
)
trained = people[
    (people["source"] == "buenos_aires")
    & people["label"].notna()
    & people["isic_id"].isin(scored_for_training)
]
TRAINED_IDS, TRAINED_PEOPLE = set(trained["isic_id"]), set(trained["person"])
PERSON = people.set_index("isic_id")["person"]
written = {}
for month in MONTHS:
    rows = (
        spark.table(AUDIT)
        .where((F.col("month") == month) & (F.col("model_version") == champion.version))
        .toPandas()
        .sort_values("isic_id", kind="stable")
        .reset_index(drop=True)
    )
    if rows.empty:
        raise RuntimeError(f"month {month}: the champion scored no images")
    assert not rows["isic_id"].duplicated().any(), f"month {month}: an image scored twice"
    images = (
        silver.where(F.col("isic_id").isin(list(rows["isic_id"]))).toPandas().set_index("isic_id")
    )
    images = images.loc[rows["isic_id"]]
    blobs = list(images["image"])
    shas = [hashlib.sha256(b).hexdigest() for b in blobs]
    if shas != list(rows["input_sha256"]):
        raise RuntimeError(f"month {month}: silver's images differ from what the champion scored")
    probs, ood = score(challenger, blobs)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    shadow = pd.DataFrame({
        "request_id": [str(uuid.uuid4()) for _ in shas], "month": month, "isic_id": list(rows["isic_id"]),
        "model_version": challenger.version, "bundle_manifest_sha256": CHALL_SHA, "input_sha256": shas,
        "label": [CLASSES[k] for k in probs.argmax(1)],
        **{f"p_{c}": probs[:, k] for k, c in enumerate(CLASSES)},
        "ood_score": ood, "abstain": ood > challenger.abstain_threshold,
        "refer_melanoma": probs[:, CLASSES.index("mel")] >= challenger.refer_threshold, "scored_utc": now,
    })  # fmt: skip
    comparison = compare(
        {
            "input_sha256": list(rows["input_sha256"]),
            "probs": rows[[f"p_{c}" for c in CLASSES]].to_numpy(float),
            "abstain": rows["abstain"].to_numpy(bool),
            "refer_melanoma": rows["refer_melanoma"].to_numpy(bool),
        },
        {
            "input_sha256": shas,
            "probs": probs,
            "abstain": shadow["abstain"].to_numpy(bool),
            "refer_melanoma": shadow["refer_melanoma"].to_numpy(bool),
        },
        labels=[None if pd.isna(v) else str(v) for v in images["label"]],
        exclude=[i in TRAINED_IDS or PERSON[i] in TRAINED_PEOPLE for i in rows["isic_id"]],
    )
    record = {
        "what": "backlog item 16: the challenger scored the champion's images of this month, not served",
        "month": month, "job_run": JOB_RUN, "code_version": CODE, "wheel_sha256": WHEEL_SHA,
        "champion": {"version": champion.version, "manifest_sha256": CHAMP_SHA},
        "challenger": {"version": challenger.version, "manifest_sha256": CHALL_SHA},
        "train_months_left_out": TRAIN_MONTHS, "comparison": comparison, "scored_utc": now,
    }  # fmt: skip
    # The comparison is written before the rows, so a failed write leaves no rows without one.
    (OUT / f"shadow_month_{month:02d}.json").write_text(json.dumps(record, indent=2) + "\n")
    spark.createDataFrame(shadow).write.mode("append").saveAsTable(SHADOW)
    written[month] = comparison["same_top_class"]["share"]
    print(month, json.dumps(comparison["same_top_class"]), flush=True)
print(json.dumps({"months": written}))
