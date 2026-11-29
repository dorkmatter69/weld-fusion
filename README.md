# weldfusion

Multimodal weld-defect research on the Intel Robotic Welding Multimodal
Dataset (4,040 welds, each with video, audio and electrical sensor streams).
The question is whether combining modalities detects weld defects better than
any one modality, and better than knowing the machine settings alone.

No dataset files, derived data or per-weld results are in this repository.
The Intel dataset is released for research use only.

## Current status (29 Nov 2026)

**Short version:** the pipeline from raw files to per-modality scores and late
fusion works end to end. No model yet beats the recipe-only baseline, and the
results that looked like real defect detection turned out to be explained by
recording session. A fair test needs data recorded on a held-out day.

### Pipeline

Each layer is built from the one before it and stored as versioned tables
(schemas in [`contract/`](contract/), design in
[docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md)):

    Session -> WeldEpisode -> Timeline -> Window (1 s, 0.5 s hop) -> Feature / embedding run

Splits are stored separately as (protocol, seed). TRAIN holds Good welds only.
A *session* is one recording folder of welds made with the same settings. All
of a session's welds stay in one split, because welds from the same session
look alike for reasons unrelated to defects.

| Step | State |
|---|---|
| Manifest -> 4,040 episodes | Done |
| Clock sync (video and audio onto the sensor clock) | Done, `clocksync-1.1.0` |
| Timelines and windows | Done: 1,773 candidate / 1,205 partial / 1,062 rejected timelines; ~924k windows |
| Contract invariant checks | All 5 pass |
| Per-modality features and classifiers | Audio stats, BEATs audio embeddings, electrical stats |
| Late fusion (weld-level scores) | Done (E07) |
| Window-level fusion, temporal localization | Not started; waits on reviewed clock maps |

**Clock sync** ([docs/CLOCK_SYNC.md](docs/CLOCK_SYNC.md)) fits each stream's
offset from arc-on, then checks it against an arc-off hold-out (within 0.12 s)
and an interior video-audio correlation check. Version 1.1.0 added explicit
strike detection in all three streams. Before it, Spatter welds (a strike spike
followed by a gap) were anchored about 0.55 s late. The fix raised the Spatter
arc-off pass rate from 19% to 46% for video and from 21% to 43% for audio.
An odd-length smoothing kernel (1.1.1) was tried and then reverted. It moved
no residual measurably (median video residual -15.8 vs -15.1 ms) and only
reshuffled welds by one frame across the 0.12 s limit. No clock map has been
human-approved yet.

Validate a build with:

    python -m weldfusion.contract validate EPISODES SPLITS \
      [--timelines T --windows W --inventory I --sample-root S --min-coverage 0.8]

The five checks:

1. No session sits in two split groups, and TRAIN holds Good welds only.
2. No table references a row that doesn't exist.
3. Sensor timestamps always increase.
4. Window coverage is sane.
5. File fingerprints are unchanged.

### Results

ROC-AUC on TEST, for the paper split and for the session split (5 seeds,
mean ± std). Experiments are tracked in MLflow under `weldops/E0x`.

| ID | Model | Paper split | Session split |
|---|---|---|---|
| E00 | Recipe parameters only (leakage baseline) | **0.893** | **0.955 ± 0.017** |
| E03b | Audio statistics + Isolation Forest | 0.68 | 0.64 |
| E05 | Electrical statistics + Isolation Forest | n/a | 0.72 ± 0.08 |
| E04 | BEATs audio embeddings (frozen) | 0.851 | 0.774 |
| E07 | Late fusion, sensors + BEATs | 0.867 | 0.777 ± 0.066 |

Findings:

- **The recipe gives the label away.** 95% of defect welds use a recipe that no
  Good weld uses. E00 sees only the settings and still beats every model.
  Every result has to be reported beside E00 and a recipe-matched test.
- **The recipe-matched results are a session effect.** In the recipe-matched
  test, Lack_of_Fusion and Warping welds are compared against Good welds that
  share their recipe. Audio stats scored 0.93 there and electrical stats
  0.76-0.82. Even so, two Good sessions with the same recipe separate as well
  as defect vs Good does. 70-94% of Good-weld score variance lies between
  sessions, and a session-level permutation test gives p ≈ 0.22. These
  numbers are not evidence of defect detection.
- **BEATs is the best single modality** (0.77 on the session split).
- **Fusion adds little.** It gains +0.016 on the paper split, about 4x the
  seed spread. On the session split the gain is within the spread.

What would settle it: defects that vary *within* a session, or a held-out
recording day. The Intel data has neither.

### Open items

- Human review of 30 sample clock maps (needed before any map is "approved").
- Excessive_Convexity and Undercut show a systematic video offset of about
  -100 ms (vs -16 ms overall) and low brightness contrast; this needs its own look.
- Spatter mid-arc current dropouts still push the sensor arc-on 4-14 s late on some welds.
- Re-run E04 and E07 from committed code for clean MLflow runs.
- A tick-level loader on top of the clock maps, for window-level fusion.
- Video embeddings (budget decision pending).
- `test_pipeline::test_sensor_table_drops_bookkeeping_columns` is a known failure.

Roadmap and evaluation rules: [docs/ROADMAP.md](docs/ROADMAP.md),
[docs/EVALUATION_CONTRACT.md](docs/EVALUATION_CONTRACT.md).

## Install

    pip install -e ".[dev]"
    PYTHONPATH=src pytest

Modal launchers (`scripts/modal_*.py`) run feature extraction and clock sync
in the cloud. Each pairs with a `*_worker.py` that does the work.

## MCAP converter (package 1)

Writes one MCAP file per weld, so a weld can be scrubbed in Foxglove.

    weldfusion scan     /path/to/dataset            # classes, modalities, sensor columns
    weldfusion convert  /path/to/dataset  out/      # one MCAP per weld + manifest.json
    weldfusion inspect  out/<stem>.mcap             # topics, counts, alignment

`--embed-every N` embeds every Nth frame as JPEG. `--sensor-hz R` sets the
sensor rate. `--limit N` converts only the first N welds. Timestamped sensor
files are refused unless you pass `--allow-unregistered-clocks`; this converter
does not apply the clock-sync offsets.

Try it without the dataset:

    python -c "from weldfusion.synth import make_sample; make_sample('demo')"
    weldfusion convert demo demo_out --embed-every 15

| Topic | Content |
|---|---|
| `/weld/meta` | Label, class id, source file names, stream properties |
| `/weld/alignment` | Sensor rate used, arc-on interval per stream, offset between streams |
| `/sensors/weld` | One message per sensor row |
| `/video/brightness` | Mean grey level per frame |
| `/video/frames` | Optional JPEG frames (`foxglove.CompressedImage`) |
| `/audio/rms` | Level per 50 ms window, when the weld has audio |

## Simulator and browser demo

The repository also carries a MuJoCo flat-coupon simulator (`weld_twin`,
install `.[sim]`) and a browser demo:

    python3 -m http.server 8765 --directory web

The demo plays synthetic telemetry, virtual PLC states and fault injections,
and can load a `WeldEpisode` JSON file. Its reviews are fixed rules, not
trained models or weld-quality decisions. To export a trace from the Python
simulator:

    python -m weldfusion.sim_export mujoco-episode.json --seed 0

## Licence note

The Intel dataset is released for research use only. No dataset files are
included here.
