# Evaluation contract (Stage 0)

Status: draft, 2026-11-23. Every experiment in [ROADMAP.md](ROADMAP.md) reports
under this contract. Media, per-weld scores and split files containing sample
IDs stay private. Only aggregates go in Git.

## Splits

- **`paper`**: the manifest `SPLIT` column, for comparison with Stemmer et al. 2024.
- **`session`**: session-disjoint, from
  `weldfusion.audio_experiment.session_resplit`. Good sessions are split
  70/15/15, and each defect category's sessions are halved between VALIDATION
  and TEST. **Seeds 0–4.** (Seed 7, used in earlier audio runs, stays as a
  reference run.)
- TRAIN holds Good welds only. VALIDATION selects epochs, thresholds and fusion
  weights. TEST is opened once per frozen configuration.
- Normalization, feature selection and any fitted preprocessing use TRAIN only.

## Metrics

For each split and seed:

- Overall Good-vs-defect ROC-AUC (`weldfusion.anomaly_eval.auc`).
- Per-defect ROC-AUC (each defect category against all TEST Good welds).
- PR-AUC overall. TEST is about 93% defective, so also report PR-AUC with Good
  as the positive class.
- Mean and standard deviation across seeds. A difference smaller than the
  seed spread is not a result.
- At a threshold chosen on VALIDATION Good welds: recall per defect and the
  false-alarm rate on TEST Good welds.

## E00: recipe-only baseline (required comparison)

Every session has one category, and the manifest records each session's recipe:
weld type, thickness, steel, current, voltage, gas pressure and robot speed.
`scripts/recipe_leakage_check.py` scores welds from the recipe alone. It reads
no recordings.

Results on the full manifest (4,040 welds, 236 sessions, 175 distinct recipes):

| Model | `paper` TEST AUC | `session` TEST AUC (5 seeds) |
|---|---|---|
| Distance to nearest Good TRAIN recipe (Good-only, like the paper) | 0.893 | 0.955 ± 0.017 |
| Random forest fit on VALIDATION recipes | 0.997 | 0.827 ± 0.117 |

**3,061 of 3,221 defect welds (95%) were made with a recipe no Good weld uses.**
Only Lack of Fusion (60/320) and Warping (100/320) share any recipe with a
Good session. Defects in this dataset were produced mainly by changing process
parameters. So a model can score highly by recognizing the recipe, for example
from arc brightness or loudness, without detecting the defect itself. The
paper's video AUC (0.898) is about the same as E00's 0.893.

Consequences for every later experiment:

1. Report E00 next to each result. A model that does not beat E00 has not shown
   that it detects defects from the signal.
2. Add a **recipe-matched** test: Lack of Fusion and Warping welds against Good
   welds with the same recipe (160 defect welds). This is the only part of the
   dataset where the recipe cannot give the answer.
3. Where possible, also report AUC within recipe-stratified groups, or after
   regressing recipe variables out of the score, and say which.
4. The session split removes session identity, not recipe identity. Both
   confounds have to be reported.

## Experiment tracking (MLflow)

Every run under this contract is logged to MLflow through
`weldfusion.tracking`. Install with `pip install -e '.[track]'`.

- **One store, on the Mac.** The default is
  `~/weldops-private/mlflow/mlflow.db` (SQLite), private and never in Git.
  Set `MLFLOW_TRACKING_URI` to point somewhere else.
- **Modal runs log from the Mac.** A Modal launcher's local entrypoint
  receives the remote job's aggregate metrics and logs them there. Modal never
  needs to reach the store, and no credentials go to Modal.
- **Layout.** One MLflow experiment per roadmap ID (`weldops/E00`,
  `weldops/E05`, ...). Each invocation is a parent run with child runs per
  `(protocol, seed)`. The parent also holds `<protocol>/<metric>_mean` and
  `_std` across seeds.
- **Tags on every parent run.** `experiment_id`, `compute` (`mac` or
  `modal`), `git_commit`, `git_dirty`, `manifest_sha256`, `command`.
- **What may be logged.** Aggregate metrics, parameters and configuration
  only. No media, per-weld scores or sample IDs go in as metrics or artifacts.
  Those stay in `~/weldops-private/` files the run references by path and hash.
- **Browsing.** `mlflow ui --backend-store-uri sqlite:///$HOME/weldops-private/mlflow/mlflow.db`
  and open `http://127.0.0.1:5000`.

E00 is already wired in: `scripts/recipe_leakage_check.py` logs 11 runs (one
parent, 2 protocols × 5 seeds). Pass `--no-mlflow` to skip logging.

## Reproducibility

Each report records the git commit, the manifest SHA-256, the split protocol and
seed, model and feature checkpoints, and the run command. With MLflow these are
the parent-run tags above; a run with `git_dirty=True` is exploratory and is
not cited as a result.
