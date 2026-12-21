"""
Model loading/scoring shared by the ML service and the offline
recalibration script, so both always score with exactly the same trees.
"""

import xgboost as xgb


def load_booster(path):
    booster = xgb.Booster()
    booster.load_model(path)
    return booster


def iteration_range(booster):
    """
    Trees to use for prediction.

    A raw Booster.predict() uses EVERY tree in the file by default. If a
    model was saved straight after early stopping it still carries the
    extra `early_stopping_rounds` trees grown past the best iteration --
    the sklearn wrapper skips those automatically, a raw Booster does not.
    The training notebook now slices the booster before saving, so this is
    normally a no-op; it is kept as a guard for models saved the old way.
    """
    best = booster.attr("best_iteration")
    n_trees = booster.num_boosted_rounds()
    if best is not None and int(best) + 1 < n_trees:
        return (0, int(best) + 1)
    return (0, 0)  # 0,0 = all trees


def predict_proba(booster, dmatrix):
    return booster.predict(dmatrix, iteration_range=iteration_range(booster))
