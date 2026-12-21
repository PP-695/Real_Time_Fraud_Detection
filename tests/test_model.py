import numpy as np
import xgboost as xgb

from common.model import iteration_range, predict_proba


def _booster_with_extra_trees():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + rng.normal(scale=2, size=400) > 0).astype(int)
    dtrain = xgb.DMatrix(X[:300], label=y[:300])
    dval = xgb.DMatrix(X[300:], label=y[300:])
    booster = xgb.train(
        {"objective": "binary:logistic", "eval_metric": "auc", "eta": 0.3},
        dtrain,
        num_boost_round=200,
        evals=[(dval, "val")],
        early_stopping_rounds=5,
        verbose_eval=False,
    )
    return booster, xgb.DMatrix(X[300:])


def test_unsliced_model_is_limited_to_best_iteration():
    booster, dm = _booster_with_extra_trees()
    best = int(booster.attr("best_iteration"))
    assert booster.num_boosted_rounds() > best + 1  # extra trees were kept
    assert iteration_range(booster) == (0, best + 1)
    expected = booster.predict(dm, iteration_range=(0, best + 1))
    assert np.allclose(predict_proba(booster, dm), expected)
    assert not np.allclose(booster.predict(dm), expected)  # the bug this guards against


def test_sliced_model_uses_all_trees():
    booster, dm = _booster_with_extra_trees()
    sliced = booster[: int(booster.attr("best_iteration")) + 1]
    assert iteration_range(sliced) == (0, 0)
