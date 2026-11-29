"""E00: how well do the manifest's recipe parameters alone separate Good from defective welds?

    PYTHONPATH=src python scripts/recipe_leakage_check.py ~/weldops-private/intel/manifest.csv [--no-mlflow]

No recordings are read. Prints aggregate AUCs only, for the paper split and for
five session-disjoint resplits (seeds 0-4). The random-forest row needs
scikit-learn and is skipped without it. Results are logged to MLflow as
experiment weldops/E00 unless --no-mlflow is given.
"""

import csv
import sys
from collections import Counter

import numpy as np

from weldfusion.anomaly_eval import auc
from weldfusion import tracking
from weldfusion.audio_experiment import cohort_from_manifest, session_resplit

NUMERIC = ("THICKNESS_MM", "CURRENT_A", "VOLTAGE_V", "GAS_BAR", "ROBOT_SPEED_CPM")
CATEGORICAL = ("WELD_TYPE", "STEEL_TYPE")
SEEDS = range(5)


def recipe(row):
    return tuple(row[c].strip() for c in CATEGORICAL + NUMERIC)


def features(rows):
    levels = {c: sorted({r[c].strip() for r in rows}) for c in CATEGORICAL}
    out = {}
    for r in rows:
        v = [float(r[c]) for c in NUMERIC]
        for c in CATEGORICAL:
            v += [float(r[c].strip() == level) for level in levels[c]]
        out[r["SUBDIRS"].strip()] = np.array(v)
    return out


def is_defect(w):
    return int(w["category"].lower() != "good")


def evaluate(cohort, X, seed):
    part = {s: [w for w in cohort if w["split"] == s] for s in ("TRAIN", "VALIDATION", "TEST")}
    tr = np.array([X[w["sample_id"]] for w in part["TRAIN"]])
    mu, sd = tr.mean(0), tr.std(0)
    sd[sd == 0] = 1
    z = lambda ws: (np.array([X[w["sample_id"]] for w in ws]) - mu) / sd
    test_y = [is_defect(w) for w in part["TEST"]]
    ztr = z(part["TRAIN"])
    # Good-only, like the paper: distance to the nearest Good TRAIN recipe.
    dist = [float(np.min(np.linalg.norm(ztr - v, axis=1))) for v in z(part["TEST"])]
    result = {"nearest_good_recipe_distance": auc(dist, test_y)}
    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError:
        return result
    rf = RandomForestClassifier(300, random_state=seed)
    rf.fit(z(part["VALIDATION"]), [is_defect(w) for w in part["VALIDATION"]])
    result["random_forest_fit_on_validation"] = auc(list(rf.predict_proba(z(part["TEST"]))[:, 1]), test_y)
    return result


def summarize(runs):
    return {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs])))
            for k in runs[0]}


def main(path, use_mlflow=True):
    rows = list(csv.DictReader(open(path, newline="")))
    X = features(rows)
    cohort = cohort_from_manifest(rows)
    good = {recipe(r) for r in rows if r["CATEGORY"].strip().lower() == "good"}
    shared = Counter(r["CATEGORY"].strip() for r in rows
                     if r["CATEGORY"].strip().lower() != "good" and recipe(r) in good)
    defects = Counter(r["CATEGORY"].strip() for r in rows if r["CATEGORY"].strip().lower() != "good")
    print(f"{len({recipe(r) for r in rows})} distinct recipes across "
          f"{len({r['DIRECTORY'] for r in rows})} sessions")
    print(f"defect welds sharing a recipe with any Good session: "
          f"{sum(shared.values())}/{sum(defects.values())}")
    for category in sorted(defects):
        print(f"  {category}: {shared[category]}/{defects[category]}")
    results = {"paper": [evaluate(cohort, X, s) for s in SEEDS],
               "session": [evaluate(session_resplit(cohort, seed=s), X, s) for s in SEEDS]}
    for name, runs in results.items():
        for metric, (mean, std) in summarize(runs).items():
            print(f"{name:8s} {metric:34s} test AUC {mean:.3f} ± {std:.3f}")
    if not use_mlflow:
        return
    with tracking.experiment_run("E00", "recipe-only", compute="mac", manifest=path,
                                 params={"features": ",".join(CATEGORICAL + NUMERIC)},
                                 command="scripts/recipe_leakage_check.py") as mlflow:
        if mlflow is None:
            return
        mlflow.log_metric("defect_welds_sharing_good_recipe", sum(shared.values()))
        for name, runs in results.items():
            for seed, metrics in zip(SEEDS, runs):
                tracking.log_split(mlflow, name, seed, {f"test_auc/{k}": v for k, v in metrics.items()})
            tracking.log_summary(mlflow, name, [{f"test_auc/{k}": v for k, v in r.items()} for r in runs])


if __name__ == "__main__":
    main(sys.argv[1], use_mlflow="--no-mlflow" not in sys.argv[2:])
