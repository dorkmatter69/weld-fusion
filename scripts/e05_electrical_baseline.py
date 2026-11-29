"""E05: Good-only electrical baseline on the feature set ``electrical-stats-v1``.

    P=~/weldops-private/intel
    # 1. features (split-independent, private; nothing fitted)
    PYTHONPATH=src python scripts/e05_electrical_baseline.py features \\
        $P/contract/episodes.v2.0.0.jsonl $P/contract-full-v2/windows.w1000-h500.v2.0.0.jsonl.gz \\
        $P/full-sample $P/features/electrical-stats-v1
    # 2. Isolation Forests on TRAIN Good welds, paper + session seeds 0-4
    PYTHONPATH=src python scripts/e05_electrical_baseline.py evaluate \\
        $P/contract/episodes.v2.0.0.jsonl $P/contract/splits.v2.0.0.jsonl.gz \\
        $P/features/electrical-stats-v1 [--no-mlflow]

``evaluate`` works on any feature set laid out the same way (weld.npz, window.npz,
run.weld.json); E03b reuses it on ``audio-stats-v1`` with ``--experiment E03b``.

Models: ``if_weld`` (one vector per weld, from its arc rows) and ``if_window``
(windows inside the arc; a weld's score is the mean of its window scores).
E00 (distance to the nearest Good TRAIN recipe) is computed on the same splits.
Prints and logs aggregates only. Per-weld scores stay in FEATURE_DIR/scores/.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from weldfusion import anomaly_baseline as ab  # noqa: E402
from weldfusion import electrical_features as ef  # noqa: E402
from weldfusion import tracking  # noqa: E402
from weldfusion.dataset import load_sensor_table  # noqa: E402

SEEDS = range(5)
MODELS = ("if_weld", "if_window", "e00_recipe")


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_features(episodes_path, windows_path, sample_root, out_dir):
    out_dir.mkdir(parents=True, exist_ok=False)
    episodes = {e["episode_id"]: e for e in read_jsonl(episodes_path)}
    by_episode = defaultdict(list)
    for w in read_jsonl(windows_path):
        if w["modality"] == "sensors":
            by_episode[w["episode_id"]].append(w)
    weld_ids, weld_x, win_ids, win_ep, win_region, win_x = [], [], [], [], [], []
    for n, (eid, windows) in enumerate(sorted(by_episode.items()), 1):
        table = load_sensor_table(sample_root / episodes[eid]["files"]["sensors"]["path"],
                                  on_non_increasing="drop")
        weld_ids.append(eid)
        weld_x.append(ef.weld_features(table, ef.arc_rows(windows)))
        for w in windows:
            if w["first_index"] is None or w["end_index"] - w["first_index"] < ef.MIN_WINDOW_SAMPLES:
                continue
            win_ids.append(w["window_id"])
            win_ep.append(eid)
            win_region.append(w["region_hint"])
            win_x.append(ef.window_features(table, w["first_index"], w["end_index"]))
        if n % 500 == 0:
            print(f"{n} welds", flush=True)
    np.savez_compressed(out_dir / "weld.npz", episode_id=np.array(weld_ids),
                        x=np.array(weld_x, dtype=np.float32), names=np.array(ef.weld_feature_names()))
    np.savez_compressed(out_dir / "window.npz", window_id=np.array(win_ids), episode_id=np.array(win_ep),
                        region_hint=np.array(win_region), x=np.array(win_x, dtype=np.float32),
                        names=np.array(ef.window_feature_names()))
    git = tracking.git_state()
    for level, dim in (("weld", len(ef.weld_feature_names())), ("window", len(ef.window_feature_names()))):
        run = {"embedding_run_id": f"sensors-{ef.FEATURE_SET_ID}-{level}-w1000-h500",
               "kind": "feature_set", "modality": "sensors", "feature_set_id": ef.FEATURE_SET_ID,
               "window_spec_id": "w1000-h500", "window_index_sha256": tracking.sha256(windows_path),
               "preprocessing": {"level": level,
                                 "rows": ("sensor rows inside arc windows" if level == "weld"
                                          else "rows [first_index, end_index) of each sensor window"),
                                 "csv_timestamps": "rows not strictly later than the last kept row dropped",
                                 "fft_bands_hz": [list(b) for b in ef.FFT_BANDS_HZ] if level == "weld" else None,
                                 "min_window_rows": ef.MIN_WINDOW_SAMPLES},
               "pooling": "none", "dim": dim, "dtype": "float32", "frozen": True,
               "code_commit": git["git_commit"] + ("+dirty" if git["git_dirty"] == "True" else ""),
               "compute": "mac", "created": date.today().isoformat()}
        (out_dir / f"run.{level}.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"{len(weld_ids)} welds, {len(win_ids)} windows -> {out_dir}")


def recipe_vector(e):
    p, r = e["process"], e["recipe"]
    return (str(p["weld_type"]), str(p["steel_type"]), float(p["thickness_mm"]), float(r["current_a"]),
            float(r["voltage_v"]), float(r["gas_bar"]), float(r["robot_speed_cpm"]))


def recipe_matrix(episodes):
    raw = {eid: recipe_vector(e) for eid, e in episodes.items()}
    levels = [sorted({v[i] for v in raw.values()}) for i in (0, 1)]
    return {eid: np.array(list(v[2:]) + [float(v[i] == lv) for i in (0, 1) for lv in levels[i]])
            for eid, v in raw.items()}


def evaluate(episodes_path, splits_path, feature_dir, use_mlflow=True, experiment="E05"):
    episodes = {e["episode_id"]: e for e in read_jsonl(episodes_path)}
    category = {k: e["labels"]["category"] for k, e in episodes.items()}
    recipe = {k: e["recipe"]["recipe_id"] for k, e in episodes.items()}
    rvec = recipe_matrix(episodes)
    weld = np.load(feature_dir / "weld.npz")
    win = np.load(feature_dir / "window.npz")
    wid = [str(x) for x in weld["episode_id"]]
    wx = weld["x"].astype(np.float64)
    arc = win["region_hint"] == "arc"
    vx, vep = win["x"][arc].astype(np.float64), win["episode_id"][arc].astype(str)
    splits = defaultdict(dict)
    for r in read_jsonl(splits_path):
        if r["reference_only"]:
            continue
        splits[(r["protocol"], r["seed"])][r["episode_id"]] = r["split"]
    plans = [("paper", s, splits[("paper", None)]) for s in SEEDS] + \
            [("session", s, splits[("session", s)]) for s in SEEDS]
    results = defaultdict(lambda: defaultdict(list))
    score_dir = feature_dir / "scores"
    score_dir.mkdir(exist_ok=True)
    for protocol, seed, split in plans:
        keep = [i for i, e in enumerate(wid) if e in split]
        ids = [wid[i] for i in keep]
        train = [i for i in keep if split[wid[i]] == "TRAIN" and category[wid[i]] == "Good"]
        scores = {}
        f = ab.isolation_forest(wx[train], seed)
        scores["if_weld"] = dict(zip(ids, f(wx[keep]).tolist()))
        train_win = np.array([split.get(e) == "TRAIN" and category[e] == "Good" for e in vep])
        g = ab.isolation_forest(vx[train_win], seed)
        ws = g(vx)
        acc = defaultdict(list)
        for e, s in zip(vep, ws):
            acc[e].append(s)
        # A weld without arc windows falls back to the TRAIN median window score.
        fallback = float(np.median(ws[train_win]))
        scores["if_window"] = {e: float(np.mean(acc[e])) if acc[e] else fallback for e in ids}
        scores["e00_recipe"] = ab.nearest_good_recipe_scores({e: rvec[e] for e in ids}, category, split)
        for model, sc in scores.items():
            results[protocol][model].append(ab.contract_metrics(sc, category, split, recipe))
        with open(score_dir / f"{protocol}-seed{seed}.jsonl", "w") as out:
            for e in ids:
                out.write(json.dumps({"episode_id": e, "split": split[e],
                                      **{m: scores[m][e] for m in scores}}) + "\n")
    summary = {p: {m: ab.summarize(runs) for m, runs in models.items()} for p, models in results.items()}
    (feature_dir / "e05_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print_summary(summary)
    if use_mlflow:
        log_mlflow(results, feature_dir, episodes_path, experiment)
    return summary


def print_summary(summary):
    for protocol, models in summary.items():
        print(f"\n== {protocol} (mean ± std over seeds) ==")
        keys = [k for k in models["if_weld"] if not k.startswith("n_") and "_n_" not in k]
        print(f"{'metric':40s}" + "".join(f"{m:>22s}" for m in MODELS))
        for k in keys:
            cells = []
            for m in MODELS:
                v = models[m].get(k)
                cells.append(f"{v[0]:.3f} ± {v[1]:.3f}" if v else "-")
            print(f"{k:40s}" + "".join(f"{c:>22s}" for c in cells))
        for k in ("n_test", "n_test_good", "recipe_matched_n_defect", "recipe_matched_n_good"):
            print(f"{k:40s}{models['if_weld'][k][0]:>22.1f}")


def log_mlflow(results, feature_dir, episodes_path, experiment="E05"):
    feature_set = json.loads((feature_dir / "run.weld.json").read_text())["feature_set_id"]
    params = {"feature_set_id": feature_set, "models": ",".join(MODELS),
              "isolation_forest_n_estimators": 300, "threshold": "VALIDATION Good q0.95",
              "weld_features": str(feature_dir / "weld.npz"),
              "weld_features_sha256": tracking.sha256(feature_dir / "weld.npz"),
              "window_features_sha256": tracking.sha256(feature_dir / "window.npz")}
    with tracking.experiment_run(experiment, f"{feature_set}-isolation-forest", compute="mac",
                                 manifest=episodes_path, params=params,
                                 command="scripts/e05_electrical_baseline.py evaluate") as mlflow:
        if mlflow is None:
            return
        for protocol, models in results.items():
            flat = [{f"{m}/{k}": v for m in MODELS for k, v in models[m][i].items()
                     if v == v} for i in range(len(SEEDS))]
            for seed, metrics in zip(SEEDS, flat):
                tracking.log_split(mlflow, protocol, seed, {k.replace("/", "."): v for k, v in metrics.items()})
            keys = set.intersection(*(set(r) for r in flat))
            tracking.log_summary(mlflow, protocol, [{k.replace("/", "."): r[k] for k in keys} for r in flat])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("features")
    for a in ("episodes", "windows", "sample_root", "out_dir"):
        f.add_argument(a, type=Path)
    e = sub.add_parser("evaluate")
    for a in ("episodes", "splits", "feature_dir"):
        e.add_argument(a, type=Path)
    e.add_argument("--no-mlflow", action="store_true")
    e.add_argument("--experiment", default="E05",
                   help="MLflow experiment ID; the evaluation works on any feature set with weld.npz/window.npz")
    args = parser.parse_args(argv)
    if args.command == "features":
        build_features(args.episodes, args.windows, args.sample_root, args.out_dir)
    else:
        evaluate(args.episodes, args.splits, args.feature_dir, use_mlflow=not args.no_mlflow,
                 experiment=args.experiment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
