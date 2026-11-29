"""Good-only anomaly baselines and the evaluation-contract metrics.

Used by E05 (electrical features); written so other feature sets can reuse it.
Everything fitted (normalisation, imputation, the model) sees TRAIN Good welds
only, per docs/EVALUATION_CONTRACT.md. Scores: higher means more likely defective.
"""

from __future__ import annotations

import numpy as np

from .anomaly_eval import auc

RECIPE_MATCHED_CATEGORIES = ("Lack_of_Fusion", "Warping")
THRESHOLD_QUANTILE = 0.95  # of VALIDATION Good scores


class TrainNormalizer:
    """z-score with TRAIN mean/std.

    NaN inputs (e.g. too few samples for an FFT) become 0, the TRAIN mean.
    Columns with no finite TRAIN value carry no information and are set to 0.
    """

    def fit(self, x: np.ndarray) -> "TrainNormalizer":
        self.valid = np.isfinite(x).any(axis=0)
        safe = np.where(self.valid, x, 0.0)
        with np.errstate(all="ignore"):
            self.mean = np.nan_to_num(np.nanmean(safe, axis=0))
            sd = np.nan_to_num(np.nanstd(safe, axis=0))
        self.std = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) / self.std
        z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        z[:, ~self.valid] = 0.0
        return z


def isolation_forest(train: np.ndarray, seed: int, n_estimators: int = 300):
    from sklearn.ensemble import IsolationForest
    norm = TrainNormalizer().fit(train)
    model = IsolationForest(n_estimators=n_estimators, random_state=seed).fit(norm.transform(train))
    return lambda x: -model.score_samples(norm.transform(x))


def average_precision(scores, labels) -> float:
    from sklearn.metrics import average_precision_score
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return float("nan")
    return float(average_precision_score(labels, scores))


def contract_metrics(scores: dict, category: dict, split: dict, recipe: dict) -> dict:
    """Metrics for one (protocol, seed). All dicts are keyed by episode_id.

    ``split`` maps to TRAIN/VALIDATION/TEST; ``category`` to the manifest
    category ("Good" or a defect); ``recipe`` to recipe_id.
    """
    test = [e for e in scores if split[e] == "TEST"]
    good_test = [e for e in test if category[e] == "Good"]
    y = [int(category[e] != "Good") for e in test]
    s = [scores[e] for e in test]
    out = {"test_auc": auc(s, y), "test_pr_auc_defect": average_precision(s, y),
           "test_pr_auc_good": average_precision([-v for v in s], [1 - v for v in y]),
           "n_test": len(test), "n_test_good": len(good_test)}
    for cat in sorted({category[e] for e in test} - {"Good"}):
        sub = good_test + [e for e in test if category[e] == cat]
        out[f"test_auc/{cat}"] = auc([scores[e] for e in sub], [int(category[e] != "Good") for e in sub])
    val_good = [scores[e] for e in scores if split[e] == "VALIDATION" and category[e] == "Good"]
    if val_good:
        thr = float(np.quantile(val_good, THRESHOLD_QUANTILE))
        out["test_false_alarm_rate"] = float(np.mean([scores[e] > thr for e in good_test])) if good_test else float("nan")
        for cat in sorted({category[e] for e in test} - {"Good"}):
            out[f"test_recall/{cat}"] = float(np.mean([scores[e] > thr for e in test if category[e] == cat]))
    out.update(recipe_matched(scores, category, split, recipe))
    return out


def recipe_matched(scores: dict, category: dict, split: dict, recipe: dict) -> dict:
    """Lack of Fusion + Warping vs Good welds with the same recipe_id, on TEST.

    The only slice where the recipe cannot give the answer. Returns NaN AUC
    when TEST holds no matched pair for this split.
    """
    test = [e for e in scores if split[e] == "TEST"]
    defects = [e for e in test if category[e] in RECIPE_MATCHED_CATEGORIES]
    good_recipes = {recipe[e] for e in test if category[e] == "Good"}
    d = [e for e in defects if recipe[e] in good_recipes]
    g = [e for e in test if category[e] == "Good" and recipe[e] in {recipe[x] for x in d}]
    res = {"recipe_matched_n_defect": len(d), "recipe_matched_n_good": len(g)}
    res["recipe_matched_auc"] = (auc([scores[e] for e in g + d], [0] * len(g) + [1] * len(d))
                                 if d and g else float("nan"))
    return res


def nearest_good_recipe_scores(recipe_vec: dict, category: dict, split: dict) -> dict:
    """E00 on the same split: distance to the nearest Good TRAIN recipe (z-scored on TRAIN)."""
    train = [e for e in recipe_vec if split[e] == "TRAIN" and category[e] == "Good"]
    norm = TrainNormalizer().fit(np.array([recipe_vec[e] for e in train]))
    ztr = norm.transform(np.array([recipe_vec[e] for e in train]))
    keys = list(recipe_vec)
    z = norm.transform(np.array([recipe_vec[e] for e in keys]))
    d = np.sqrt(((z[:, None, :] - ztr[None, :, :]) ** 2).sum(-1)).min(1)
    return dict(zip(keys, d.tolist()))


def summarize(runs: list[dict]) -> dict:
    """Mean and std across seeds for every numeric metric (NaN-aware)."""
    keys = sorted({k for r in runs for k in r})
    out = {}
    for k in keys:
        v = np.array([r.get(k, np.nan) for r in runs], dtype=float)
        if np.all(np.isnan(v)):
            continue
        out[k] = (float(np.nanmean(v)), float(np.nanstd(v)), int(np.sum(~np.isnan(v))))
    return out
