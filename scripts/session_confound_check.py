"""Within-session check on a feature set's recipe-matched result.

    P=~/weldops-private/intel
    PYTHONPATH=src python scripts/session_confound_check.py $P/contract/episodes.v2.0.0.jsonl \\
        $P/features/audio-stats-v1 [--models if_weld,if_window] [--out FILE]

Every Intel session holds one category, so a recipe-matched AUC (Lack of Fusion
and Warping vs Good welds with the same recipe) can come from telling sessions
apart (recording day, microphone placement) rather than from the defect. Three
checks, on the per-weld scores ``scores/<protocol>-seed<k>.jsonl`` written by
``e05_electrical_baseline.py evaluate``, using welds outside TRAIN only:

1. Session null. In each matched recipe, the AUC between every pair of sessions:
   Good vs Good (same label, so any separation is session identity) next to
   defect vs Good. Separation is reported direction-free, max(AUC, 1 - AUC).
2. Session-level permutation. Within each recipe, the defect/Good labels are
   permuted across whole sessions (every distinct assignment), and the pooled
   recipe-matched AUC recomputed. p = share of assignments at least as high as
   the observed one. With few sessions the smallest reachable p is coarse.
3. Between-session share of score variance among Good welds (one-way ICC).

Prints aggregates only (no session or weld IDs) and writes them as JSON.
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
from weldfusion.anomaly_baseline import RECIPE_MATCHED_CATEGORIES  # noqa: E402
from weldfusion.anomaly_eval import auc  # noqa: E402


def icc(groups: list[np.ndarray]) -> float:
    """One-way random-effects ICC(1): between-group share of variance."""
    groups = [g for g in groups if len(g) >= 2]
    if len(groups) < 2:
        return float("nan")
    k = np.mean([len(g) for g in groups])
    grand = np.mean(np.concatenate(groups))
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (len(groups) - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / sum(len(g) - 1 for g in groups)
    return float((msb - msw) / (msb + (k - 1) * msw)) if msb + (k - 1) * msw > 0 else float("nan")


def check(rows: list[dict], model: str, eps: dict, splits=("VALIDATION", "TEST")) -> dict:
    by_recipe = defaultdict(lambda: defaultdict(list))  # recipe -> session -> scores
    label = {}
    good_sessions = defaultdict(list)
    for r in rows:
        if r["split"] not in splits:
            continue
        e = eps[r["episode_id"]]
        cat, sess = e["labels"]["category"], e["source"]["session_id"]
        if cat == "Good":
            good_sessions[sess].append(r[model])
        if cat == "Good" or cat in RECIPE_MATCHED_CATEGORIES:
            by_recipe[e["recipe"]["recipe_id"]][sess].append(r[model])
            label[sess] = int(cat != "Good")
    groups = {}
    for rec, sessions in by_recipe.items():
        labs = {label[s] for s in sessions}
        if labs == {0, 1}:
            groups[rec] = {s: np.array(v) for s, v in sessions.items()}

    def pooled_auc(assign):
        s, y = [], []
        for rec, sessions in groups.items():
            for sess, v in sessions.items():
                s += v.tolist()
                y += [assign[sess]] * len(v)
        return auc(s, y)

    observed = pooled_auc(label) if groups else float("nan")
    gg, dg = [], []
    for sessions in groups.values():
        for a, b in itertools.combinations(sessions, 2):
            if label[a] == label[b] == 1:
                continue
            x = auc(np.r_[sessions[a], sessions[b]].tolist(),
                    [0] * len(sessions[a]) + [1] * len(sessions[b]))
            (gg if label[a] == label[b] == 0 else dg).append(max(x, 1 - x))
    # every distinct relabelling that keeps each recipe's defect-session count
    per_recipe = []
    for sessions in groups.values():
        names = list(sessions)
        n_def = sum(label[s] for s in names)
        per_recipe.append([{s: int(s in chosen) for s in names}
                           for chosen in itertools.combinations(names, n_def)])
    perm = [pooled_auc({k: v for part in combo for k, v in part.items()})
            for combo in itertools.product(*per_recipe)] if groups else []
    return {
        "recipe_groups": len(groups),
        "defect_sessions": sum(label[s] for g in groups.values() for s in g),
        "good_sessions": sum(1 - label[s] for g in groups.values() for s in g),
        "welds": int(sum(len(v) for g in groups.values() for v in g.values())),
        "recipe_matched_auc": observed,
        "good_vs_good_separation": gg,
        "defect_vs_good_separation": dg,
        "permutations": len(perm),
        "perm_p": (float(np.mean([p >= observed - 1e-12 for p in perm])) if perm else float("nan")),
        "perm_auc_median": float(np.median(perm)) if perm else float("nan"),
        "icc_good_all_sessions": icc(list(map(np.array, good_sessions.values()))),
    }


def summarize(results: list[dict]) -> dict:
    def ms(v):
        v = np.array([x for x in v if x == x], dtype=float)
        return [float(v.mean()), float(v.std()), int(v.size)] if v.size else None
    gg = [x for r in results for x in r["good_vs_good_separation"]]
    dg = [x for r in results for x in r["defect_vs_good_separation"]]
    return {
        "recipe_matched_auc": ms([r["recipe_matched_auc"] for r in results]),
        "perm_p": ms([r["perm_p"] for r in results]),
        "perm_auc_median": ms([r["perm_auc_median"] for r in results]),
        "permutations": ms([r["permutations"] for r in results]),
        "good_vs_good_separation_median": float(np.median(gg)) if gg else None,
        "good_vs_good_pairs": len(gg),
        "defect_vs_good_separation_median": float(np.median(dg)) if dg else None,
        "defect_vs_good_pairs": len(dg),
        "share_gg_pairs_separating_at_least_0.8": float(np.mean(np.array(gg) >= 0.8)) if gg else None,
        "share_dg_pairs_separating_at_least_0.8": float(np.mean(np.array(dg) >= 0.8)) if dg else None,
        "icc_good": ms([r["icc_good_all_sessions"] for r in results]),
        "seeds_with_matched_groups": sum(r["recipe_groups"] > 0 for r in results),
        "sessions_defect_good": ms([r["defect_sessions"] for r in results]) and [
            ms([r["defect_sessions"] for r in results])[0], ms([r["good_sessions"] for r in results])[0]],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", type=Path)
    ap.add_argument("feature_dir", type=Path)
    ap.add_argument("--models", default="if_weld,if_window")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    eps = {}
    for line in args.episodes.open():
        e = json.loads(line)
        eps[e["episode_id"]] = e
    out = {}
    for path in sorted((args.feature_dir / "scores").glob("*-seed*.jsonl")):
        protocol, seed = path.stem.split("-seed")
        rows = [json.loads(line) for line in path.open()]
        for model in args.models.split(","):
            for split_set in (("TEST",), ("VALIDATION", "TEST")):
                key = (protocol, model, "+".join(split_set))
                out.setdefault(key, []).append(check(rows, model, eps, split_set))
    summary = {"|".join(k): summarize(v) for k, v in out.items()}
    for k, v in summary.items():
        print(k, json.dumps(v))
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
