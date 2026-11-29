"""E07: weld-level late fusion of independent single-modality anomaly scores.

    P=~/weldops-private/intel
    PYTHONPATH=src python scripts/e07_late_fusion.py $P/contract/episodes.v2.0.0.jsonl \\
        $P/fusion/e07-sensors-audio \\
        sensors=$P/features/electrical-stats-v1:if_weld audio=$P/features/audio-stats-v1:if_weld [--no-mlflow]

Reads each modality's per-weld scores (``scores/<protocol>-seed<k>.jsonl`` from
``e05_electrical_baseline.py evaluate``) for the same (protocol, seed), per
docs/DATA_CONTRACT.md section 6. Every modality was fitted on TRAIN Good welds
only; fusion adds:

- ``late_mean``: mean of the modalities' z-scores, each z-scored with the TRAIN
  Good mean and std of that modality. Nothing is fitted on labels beyond TRAIN Good.
- ``late_weighted``: weighted mean of the same z-scores; the weights (grid of
  0.05, summing to 1) maximise VALIDATION AUC. VALIDATION only, never TEST.
- ``late_max``: the largest z-score (flags a weld that any modality finds odd).

Each single modality and E00 are reported on the same welds next to the fusions.
Per-weld scores stay in OUT/scores/; stdout and MLflow get aggregates only.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from weldfusion import anomaly_baseline as ab  # noqa: E402
from weldfusion import tracking  # noqa: E402
from weldfusion.anomaly_eval import auc  # noqa: E402

GRID = 0.05


def read_scores(path: Path, model: str) -> tuple[dict, dict]:
    scores, split = {}, {}
    for line in path.open():
        r = json.loads(line)
        scores[r["episode_id"]] = r[model]
        split[r["episode_id"]] = r["split"]
        if "e00_recipe" in r:
            scores.setdefault("__e00__", {})[r["episode_id"]] = r["e00_recipe"]
    return scores, split


def weight_grid(n: int):
    steps = int(round(1 / GRID))
    for c in itertools.product(range(steps + 1), repeat=n - 1):
        if sum(c) <= steps:
            yield np.array(list(c) + [steps - sum(c)]) / steps


def fuse(mod_scores: dict, split: dict, category: dict) -> dict:
    names = list(mod_scores)
    ids = sorted(set.intersection(*(set(s) for s in mod_scores.values())))
    train_good = [e for e in ids if split[e] == "TRAIN" and category[e] == "Good"]
    z = {}
    for m in names:
        v = np.array([mod_scores[m][e] for e in train_good], dtype=float)
        mu, sd = float(np.mean(v)), float(np.std(v)) or 1.0
        z[m] = np.array([(mod_scores[m][e] - mu) / sd for e in ids])
    Z = np.stack([z[m] for m in names], 1)
    val = np.array([split[e] == "VALIDATION" for e in ids])
    yv = np.array([int(category[e] != "Good") for e in ids])[val]
    best_w, best_auc = None, -1.0
    for w in weight_grid(len(names)):
        a = auc((Z[val] @ w).tolist(), yv.tolist())
        if a > best_auc + 1e-12:
            best_w, best_auc = w, a
    out = {m: dict(zip(ids, z[m].tolist())) for m in names}
    out["late_mean"] = dict(zip(ids, Z.mean(1).tolist()))
    out["late_weighted"] = dict(zip(ids, (Z @ best_w).tolist()))
    out["late_max"] = dict(zip(ids, Z.max(1).tolist()))
    info = {f"weight/{m}": float(w) for m, w in zip(names, best_w)}
    info["validation_auc_weighted"] = best_auc
    return out, info, ids


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("inputs", nargs="+", help="name=FEATURE_DIR:MODEL")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)
    eps = {}
    for line in args.episodes.open():
        e = json.loads(line)
        eps[e["episode_id"]] = e
    category = {k: e["labels"]["category"] for k, e in eps.items()}
    recipe = {k: e["recipe"]["recipe_id"] for k, e in eps.items()}
    inputs = {}
    for spec in args.inputs:
        name, rest = spec.split("=", 1)
        fdir, model = rest.rsplit(":", 1)
        inputs[name] = (Path(fdir).expanduser(), model)
    first = next(iter(inputs.values()))[0]
    runs = sorted(p.stem for p in (first / "scores").glob("*-seed*.jsonl"))
    (args.out_dir / "scores").mkdir(parents=True, exist_ok=True)
    results = defaultdict(lambda: defaultdict(list))
    weights = defaultdict(list)
    for run in runs:
        protocol, seed = run.split("-seed")
        mod, split, e00 = {}, None, None
        for name, (fdir, model) in inputs.items():
            s, sp = read_scores(fdir / "scores" / f"{run}.jsonl", model)
            e00 = e00 or s.pop("__e00__", None)
            s.pop("__e00__", None)
            if split is not None:
                assert all(split[e] == sp[e] for e in set(split) & set(sp)), f"{name}: split mismatch in {run}"
            split = {**(split or {}), **sp}
            mod[name] = s
        fused, info, ids = fuse(mod, split, category)
        fused["e00_recipe"] = {e: e00[e] for e in ids}
        weights[protocol].append(info)
        for model, sc in fused.items():
            results[protocol][model].append(ab.contract_metrics(sc, category, split, recipe))
        with open(args.out_dir / "scores" / f"{run}.jsonl", "w") as f:
            for e in ids:
                f.write(json.dumps({"episode_id": e, "split": split[e], **{m: fused[m][e] for m in fused}}) + "\n")
    summary = {p: {m: ab.summarize(r) for m, r in models.items()} for p, models in results.items()}
    summary_w = {p: ab.summarize(w) for p, w in weights.items()}
    (args.out_dir / "e07_summary.json").write_text(json.dumps(
        {"inputs": {k: [str(v[0]), v[1]] for k, v in inputs.items()}, "metrics": summary,
         "fusion_weights": summary_w}, indent=2) + "\n")
    keys = ("test_auc", "test_pr_auc_good", "test_false_alarm_rate", "recipe_matched_auc")
    for p, models in summary.items():
        print(f"\n== {p} (mean ± std over seeds; n_test {models['late_mean']['n_test'][0]:.0f}) ==")
        print(f"{'model':16s}" + "".join(f"{k:>26s}" for k in keys))
        for m, met in models.items():
            print(f"{m:16s}" + "".join(f"{met[k][0]:>17.3f} ± {met[k][1]:.3f}" if k in met else f"{'-':>26s}"
                                      for k in keys))
        print("weights:", {k: [round(x, 3) for x in v[:2]] for k, v in summary_w[p].items()})
    if not args.no_mlflow:
        params = {f"input.{k}": f"{Path(v[0]).name}:{v[1]}" for k, v in inputs.items()}
        params.update({"weights": f"VALIDATION AUC grid {GRID}", "normalisation": "TRAIN Good z-score"})
        with tracking.experiment_run("E07", "late-fusion-" + "-".join(inputs), compute="mac",
                                     manifest=args.episodes, params=params,
                                     command="scripts/e07_late_fusion.py") as mlflow:
            if mlflow is not None:
                for protocol, models in results.items():
                    n = len(next(iter(models.values())))
                    flat = [{f"{m}.{k.replace('/', '.')}": v for m in models for k, v in models[m][i].items()
                             if v == v} for i in range(n)]
                    for i, metrics in enumerate(flat):
                        tracking.log_split(mlflow, protocol, i, metrics)
                    common = set.intersection(*(set(r) for r in flat))
                    tracking.log_summary(mlflow, protocol, [{k: r[k] for k in common} for r in flat])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
