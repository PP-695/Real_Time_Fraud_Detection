"""
Recalibrates the model's decision threshold for the *live* fraud prevalence
(the producer injects ~2% fraud), rather than the training-set prevalence
(~13%).

The model itself is NOT retrained -- its ranking of transactions by risk
doesn't need to change, only the operating point (threshold) at which we
call a transaction "fraud". TPR/FPR are prevalence-invariant (computed
conditional on the true class), so we can reconstruct precision at any
target prevalence pi via Bayes' theorem:

    precision(pi) = (pi * TPR) / (pi * TPR + (1 - pi) * FPR)

Data discipline (mirrors the notebook's time-based 60/20/20 split):
  * the threshold is SELECTED on the validation split only;
  * the chosen threshold is REPORTED on the held-out test split only.
The training rows are never scored here -- the model has already seen
them, so including them would make the ROC curve (and therefore the
chosen threshold) look better than the model really is.

Run inside the training image (the host Python env has none of these):

    docker build -t fraud-training -f scripts/Dockerfile.training .
    docker run --rm -v "$(pwd):/work" fraud-training \
        python scripts/recalibrate_threshold.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from common.model import load_booster, predict_proba  # noqa: E402

CSV_PATH = os.environ.get("FRAUD_CSV", os.path.join(REPO_ROOT, "Syn_dataset", "fraud_dataset_5l.csv"))
MODEL_PATH = os.path.join(REPO_ROOT, "ml_service", "fraud_detection_model.json")
METADATA_PATH = os.path.join(REPO_ROOT, "ml_service", "model_metadata.json")

TRAIN_RATIO = 0.6
VAL_RATIO = 0.2

LIVE_PREVALENCE = float(os.environ.get("LIVE_PREVALENCE", "0.02"))  # matches producer's is_fraud rate
# A precision floor much above ~0.15 forces the threshold so high that recall
# collapses. In fraud detection a missed fraud case is normally far costlier
# than a false alarm, so a low floor that stays out of the way of the natural
# max-F1 operating point is the safer default -- raise it only if the
# false-alarm *volume* becomes the actual operational bottleneck.
PRECISION_FLOOR = float(os.environ.get("PRECISION_FLOOR", "0.10"))


def live_precision(prevalence, tpr, fpr):
    denom = prevalence * tpr + (1 - prevalence) * fpr
    return np.where(denom > 0, (prevalence * tpr) / np.where(denom > 0, denom, 1), 0.0)


def live_f1(precision, recall):
    denom = precision + recall
    return np.where(denom > 0, 2 * precision * recall / np.where(denom > 0, denom, 1), 0.0)


def rates_at(y, probs, threshold):
    pred = probs >= threshold
    pos, neg = (y == 1), (y == 0)
    tpr = float((pred & pos).sum() / max(pos.sum(), 1))
    fpr = float((pred & neg).sum() / max(neg.sum(), 1))
    return tpr, fpr


def project(y, probs, threshold):
    """Precision/recall/F1 at `threshold`, re-projected to LIVE_PREVALENCE."""
    tpr, fpr = rates_at(y, probs, threshold)
    p = float(live_precision(LIVE_PREVALENCE, np.array(tpr), np.array(fpr)))
    f = float(live_f1(np.array(p), np.array(tpr)))
    return {"threshold": float(threshold), "precision": p, "recall": tpr, "f1": f, "fpr": fpr}


def main():
    with open(METADATA_PATH) as f:
        metadata = json.load(f)
    feature_columns = metadata["feature_columns"]
    # The notebook's own threshold; kept separately once this script has overwritten optimal_threshold.
    notebook_threshold = float(metadata.get("notebook_threshold", metadata["optimal_threshold"]))

    print(f"Loading model from {MODEL_PATH} ...", flush=True)
    booster = load_booster(MODEL_PATH)

    print(f"Loading dataset from {CSV_PATH} ...", flush=True)
    df = pd.read_csv(CSV_PATH).sort_values("timestamp").reset_index(drop=True)
    train_end = int(len(df) * TRAIN_RATIO)
    val_end = int(len(df) * (TRAIN_RATIO + VAL_RATIO))
    val, test = df.iloc[train_end:val_end], df.iloc[val_end:]

    def score(part):
        dm = xgb.DMatrix(part[feature_columns], feature_names=feature_columns)
        return part["fraud_label"].values, predict_proba(booster, dm)

    y_val, p_val = score(val)
    y_test, p_test = score(test)

    # ---- select on validation ----
    fpr, tpr, thresholds = roc_curve(y_val, p_val)
    # roc_curve's first threshold is +inf (a sentinel for "predict nothing
    # positive") -- drop it, it's not a usable operating point.
    fpr, tpr, thresholds = fpr[1:], tpr[1:], thresholds[1:]
    precision = live_precision(LIVE_PREVALENCE, tpr, fpr)
    f1 = live_f1(precision, tpr)

    floor_mask = precision >= PRECISION_FLOOR
    if floor_mask.any():
        candidate_idx = np.where(floor_mask)[0]
        best_idx = candidate_idx[np.argmax(f1[candidate_idx])]
        selection_note = f"max F1 on validation subject to precision >= {PRECISION_FLOOR}"
    else:
        best_idx = int(np.argmax(f1))
        selection_note = (
            f"no threshold cleared the {PRECISION_FLOOR} precision floor on validation; "
            f"fell back to unconstrained max F1"
        )
    new_threshold = float(thresholds[best_idx])

    # ---- report on test ----
    new_test = project(y_test, p_test, new_threshold)
    old_test = project(y_test, p_test, notebook_threshold)

    print(f"\n=== Threshold recalibration (live prevalence = {LIVE_PREVALENCE:.1%}) ===")
    print(f"Selection rule: {selection_note}")
    print(f"Test ROC-AUC = {roc_auc_score(y_test, p_test):.4f}  (prevalence-invariant)\n")
    print("Metrics below are on the TEST split, re-projected to live prevalence:")
    print(f"{'':24s}{'threshold':>11s}{'precision':>11s}{'recall':>11s}{'f1':>11s}{'FPR':>9s}")
    for name, m in (("notebook threshold", old_test), ("recalibrated", new_test)):
        print(
            f"{name:24s}{m['threshold']:11.4f}{m['precision']:11.4f}{m['recall']:11.4f}{m['f1']:11.4f}{m['fpr']:9.4f}"
        )

    metadata.setdefault("notebook_threshold", notebook_threshold)
    metadata["optimal_threshold"] = new_threshold
    metadata["performance_live_2pct"] = {
        **new_test,
        "evaluated_on": "test split (last 20% by time), re-projected to live prevalence",
        "threshold_selected_on": "validation split (60-80% by time)",
        "test_roc_auc": float(roc_auc_score(y_test, p_test)),
        "test_average_precision_at_training_prevalence": float(average_precision_score(y_test, p_test)),
        "prevalence_assumed": LIVE_PREVALENCE,
        "precision_floor_used": PRECISION_FLOOR,
        "selection_rule": selection_note,
        "notebook_threshold_under_same_prevalence": old_test,
    }
    metadata.pop("old_threshold_under_same_prevalence", None)

    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=4)
        f.write("\n")

    print(f"\nWrote optimal_threshold={new_threshold:.4f} to {METADATA_PATH}")


if __name__ == "__main__":
    main()
