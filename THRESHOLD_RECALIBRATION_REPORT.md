# Threshold Recalibration Report

> Answers one question: **why did live precision/recall (~84% recall, ~6% precision) look so different from the numbers in the notebook (~81% recall, ~30% precision), and what exactly was changed to fix it?**

**Short answer:** the training data's fraud rate (13%) doesn't match live traffic's fraud rate (2%). That is a base-rate mismatch, not a modeling error, so the fix is to move the decision threshold, not to change the model.

> **Revision (Dec 2026).** A review found three methodology bugs in the first version of this analysis, all now fixed. The conclusions above still hold; the numbers below are the corrected ones.
> 1. **Early stopping used the test set.** The notebook's `eval_set` ended with `(X_test, y_test)`, and XGBoost early-stops on the last entry, so the test set chose the number of trees. It now early-stops on the validation set and the model was retrained (best iteration 16, 17 trees).
> 2. **The served model was not the evaluated model.** The old model file held 39 trees but `best_iteration` was 8. The notebook's sklearn wrapper scored with 9 trees; the ML service's raw `Booster.predict()` scored with all 39. The notebook now saves only the best trees, and `common/model.py` applies `iteration_range` as a guard.
> 3. **The threshold was selected on data the model had trained on.** `recalibrate_threshold.py` scored all 500k rows, 60% of which were training rows. It now **selects** the threshold on the validation split and **reports** it on the held-out test split only.

---

## 1. The symptom

| | Recall | Precision |
|---|---|---|
| Notebook (`fraud-detection-xgboost.ipynb`, test set, 13% fraud) | 81.3% | 29.4% |
| Live pipeline at the notebook threshold (observed, 2% fraud) | ~84% | ~6% |

Recall roughly matched. Precision collapsed. That asymmetry is the clue.

## 2. Root cause: training data and live data have different fraud rates

From the notebook's own time-based split:

```
Training Set:   Fraud rate: 13.06%
Validation Set: Fraud rate: 13.18%
Test Set:       Fraud rate: 13.20%
```

Live traffic, from `producer/producer.py`:
```python
is_fraud = random.random() < 0.02
```

So the threshold was tuned on a validation set with **13% fraud**, then deployed against traffic with **2% fraud**: about 6.5x more legitimate transactions around every fraud case.

## 3. Why this explains precision collapsing but not recall

- **Recall** = TP / (TP + FN) is computed only over actual fraud rows. It doesn't care how many legitimate transactions surround them, so it transfers between fraud rates almost unchanged.
- **Precision** = TP / (TP + FP). The FP count scales with the number of legitimate transactions, so the same model at the same threshold has much worse precision when fraud is rarer.

This is exact, via Bayes' theorem:
```
precision(π) = (π · TPR) / (π · TPR + (1 - π) · FPR)
```
where π is the fraud prevalence and TPR/FPR are the model's true/false positive rates at a threshold. TPR and FPR don't depend on prevalence, because each is computed within one true class.

**Check:** re-projecting the notebook threshold (0.50) from 13% to 2% prevalence on the test split gives **precision 5.3%, recall 81.5%**, which matches the ~6% / ~84% seen live.

## 4. What was changed

`scripts/recalibrate_threshold.py` reloads the trained model and, without calling `.fit()`:

1. scores the **validation** split (rows 60–80% by time), builds the ROC curve, re-projects precision at every threshold to 2% prevalence, and picks the threshold with the best F1 subject to precision ≥ 10% (`PRECISION_FLOOR`, configurable);
2. scores the **test** split (last 20% by time) and reports precision/recall/F1 at that threshold, re-projected the same way.

It writes the result to `ml_service/model_metadata.json`: `optimal_threshold` is the threshold the ML service uses, `notebook_threshold` keeps the original, and `performance_live_2pct` holds the test-split numbers.

```bash
docker build -t fraud-training -f scripts/Dockerfile.training scripts/
docker run --rm -v "$(pwd):/work" fraud-training python scripts/recalibrate_threshold.py
```

## 5. Metrics: before vs. after, at 2% live prevalence (test split)

| Threshold | Precision | Recall | F1 | False-positive rate |
|---|---|---|---|---|
| 0.50 (notebook) | 5.3% | 81.5% | 0.100 | 29.6% |
| **0.703 (recalibrated, live setting)** | **13.9%** | **27.5%** | **0.185** | **3.5%** |

Test ROC-AUC is **0.842** either way; the threshold doesn't change how well the model ranks transactions.

This is a real trade-off, not a free win. The recalibrated threshold cuts false alarms from about 30% of legitimate transactions to 3.5% and raises precision 2.6x, but recall drops from about 82% to 28%. Both rows are honest estimates from the same model; which one is "right" depends on the cost of a missed fraud versus a manual review. To get recall back near 80%, the precision floor has to come down to about 5%, which is where the old threshold already was.

**Live numbers are higher than these.** The live producer is a different, simpler generator than the one behind the training CSV, so live fraud is easier to spot than test-set fraud. The pipeline measures live precision and recall against delayed ground truth (see `BENCHMARKS.md`). Quote the test-split numbers above as the model's quality; the live numbers only describe this simulator.

## 6. Why retraining wouldn't have fixed the precision gap

The model's ability to separate fraud from non-fraud (AUC 0.84) was never the problem. The threshold search in the notebook ("recall ≥ 0.80, then maximize precision") measured precision on a 13%-fraud validation set and reported it as if it would hold live. Retraining the same model on the same data and repeating the same search gives the same mismatch. The fix is to estimate precision at the real deployment prevalence before choosing the threshold.

(The model *was* retrained in the Dec 2026 revision, but to fix the early-stopping leak above, not the base-rate problem. Train and test AUC are 0.845 and 0.842, so the model isn't overfitting; the ceiling comes from how noisy the dataset's labels are.)
