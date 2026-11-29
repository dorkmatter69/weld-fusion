# WeldOps data contract (draft)

Status: **draft for review, 2026-11-25.** Nothing here is implemented yet.
It extends `contract/weld-episode.schema.json` (v1.0.0) and
`contract/clock-map.schema.json` (v1.0.0) and sits under the
[evaluation contract](EVALUATION_CONTRACT.md) and the [roadmap](ROADMAP.md).

The backbone is one chain of keys:

```
Session ─1:n─ WeldEpisode ─1:n─ Timeline ─1:n─ Window ─1:n─ Embedding / Feature
   │              │                 (one per clock-map    (one per window   (one per encoder run)
   │              │                  version)               spec)
   │              └─1:n─ AnnotationInterval  (projected onto windows through a Timeline)
   └─1:n─ SplitAssignment  (per protocol and seed)
```

The same relationships as an ER diagram (PK = primary key, FK = foreign key):

```mermaid
erDiagram
    SESSION ||--o{ WELD_EPISODE : contains
    SESSION ||--o{ SPLIT_ASSIGNMENT : "assigned per protocol+seed"
    WELD_EPISODE ||--o{ TIMELINE : "one per clock-map version"
    TIMELINE ||--o{ WINDOW : "one grid per window spec"
    WINDOW_SPEC ||--o{ WINDOW : defines
    WINDOW ||--o{ EMBEDDING : "one per encoder run"
    EMBEDDING_RUN ||--o{ EMBEDDING : produces
    WINDOW ||--o{ FEATURE : "one per feature set"
    WELD_EPISODE ||--o{ PREDICTION : "weld-level score"
    WINDOW |o--o{ PREDICTION : "window-level score"
    WELD_EPISODE ||--o{ ANNOTATION_INTERVAL : "expert labels"
    ANNOTATION_SET ||--o{ ANNOTATION_INTERVAL : groups

    SESSION { string session_id PK }
    WELD_EPISODE {
        string episode_id PK
        string source_key UK
        string session_id FK
        string category
        string recipe_id
    }
    SPLIT_ASSIGNMENT {
        string protocol PK
        int seed PK
        string session_id PK
        string split
    }
    TIMELINE {
        string timeline_id PK
        string episode_id FK
        string clock_map_sha256
        string status
    }
    WINDOW_SPEC { string window_spec_id PK }
    WINDOW {
        string window_id PK
        string modality PK
        string timeline_id FK
        string window_spec_id FK
        int k
        float t_start_ref_s
        float coverage
    }
    EMBEDDING_RUN { string embedding_run_id PK }
    EMBEDDING {
        string window_id PK
        string embedding_run_id PK
        vector vector
    }
    FEATURE {
        string window_id PK
        string feature_set_id PK
    }
    PREDICTION {
        string prediction_run_id PK
        string episode_id FK
        string window_id FK
        string protocol
        int seed
        float score
    }
    ANNOTATION_SET { string annotation_set_id PK }
    ANNOTATION_INTERVAL {
        string annotation_id PK
        string annotation_set_id FK
        string episode_id FK
        string annotated_stream
        float t_start_stream_s
    }
```

Each arrow is a foreign key. Each derived object records the SHA-256 of what it
was built from. **Nothing downstream can change the identity of an episode.**
A new clock map makes a new Timeline. A new window size makes a new window
spec. A new encoder makes a new embedding run. Expert annotations live in their
own table. The episode stays the same in every case.

## Which object answers which question

| Object | Question it answers | Section |
|---|---|---|
| WeldEpisode | What was welded, with which recipe, in which session, from which files, and what is its weld-level category? | 1 |
| SplitAssignment | Which split is this session in, for this protocol and seed? | 2 |
| Timeline (clock alignment) | When did each stream's observations happen on the reference clock, and how sure are we? | 3 |
| Window | Which observations from each modality belong to the same time interval, and what is missing? | 4 |
| Embedding (VideoMAE / V-JEPA, BEATs) | What visual or acoustic patterns are in this window? | 5 |
| Feature (electrical stats, FFT / STFT) | What do the electrical signals and their frequency content look like in this window or weld? | 5 |
| Prediction | What did a frozen model say about this weld or window? | 6 |
| AnnotationInterval | When, according to a named reviewer, did a defect start and end? | 7 |
| State estimate (Kalman, stage 4) | What physical state do we estimate from noisy measurements? | 8 |

The fusion transformer (stage 3) is a consumer of Windows and Embeddings. It
adds no table of its own except Predictions.

## General rules

- **Create-only, versioned files.** Every table has a `*_version` and records
  the SHA-256 of its inputs. A change makes a new file. Nothing is edited in place.
- **Private by default.** Tables with episode IDs, timestamps, vectors or
  scores live under `~/weldops-private/intel/contract/` (mirrored to the
  private GCS bucket). Only JSON schemas, code and aggregate metrics go in Git.
- **Formats.** Episode records are JSON (one per weld) plus a Parquet index of
  all episodes. Windows, embeddings, features, predictions and annotations are
  Parquet. Schemas live in `contract/*.schema.json`.
- **Times.** All reference-clock times are seconds, float64, named `*_ref_s`.
  Stream-local times are named `*_stream_s`. Intervals are half-open
  `[start, end)`.
- **Uncertainty is a field, not a footnote.** Any time derived from alignment
  carries an interval or a ± value.

---

## 1. WeldEpisode (pipeline step 1)

One record per physical weld recording. It holds only facts that came with the
source data. Anything we compute lives elsewhere.

### Identity

| Field | Rule |
|---|---|
| `source_key` | The manifest's `SUBDIRS`, e.g. `<session_folder>/MM-DD-YY-NNNN-CC`. The only natural key. |
| `episode_id` | `intel-<stem>-<sha256(source_key)[:12]>`, as `episode_export` already does. Derived from `source_key` only. |
| `session_id` | The manifest's `DIRECTORY`. 236 sessions. |
| `sample_stem` | Last path component, e.g. `MM-DD-YY-NNNN-CC`. **Not unique** (see finding A). Never used as a key. |

`episode_id` never depends on labels, splits, clock maps, windows or
annotations, so none of those can change it.

### Contents

| Block | Fields | Source |
|---|---|---|
| `source` | `dataset`, `dataset_release`, `source_key`, `session_id`, `sample_stem`, `use: research` | Manifest |
| `process` | `weld_type`, `steel_type`, `thickness_mm` | Manifest |
| `recipe` | `current_a`, `voltage_v`, `gas_bar`, `robot_speed_cpm`, plus `recipe_id` = hash of the seven recipe fields (the same tuple E00 uses) | Manifest |
| `labels` | `category`, `label_level: "weld"`, `label_source: "intel_manifest"` | Manifest |
| `files` | Per stream (`sensors`, `video`, `audio`, `post_weld_images[]`): `uri`, `sha256`, `bytes`, and container facts: video `header_fps`, `frames`, `codec`, `muxer`; audio `sample_rate_hz`, `samples`; sensors `rows`, `columns`, `first_timestamp_local`, `timezone: null` | Files (the same facts the clock map's `stream_facts` holds) |
| `provenance` | `manifest_sha256`, `exporter_version`, `git_commit`, `created` | Exporter |
| `timeline_refs[]` | References to Timelines (section 3): `timeline_id`, `uri`, `sha256`, `status` | Added as maps are built; never part of identity |

### Changes from WeldEpisode v1.0.0 (proposed v2.0.0)

1. **Remove `labels.split`.** A split is a property of a protocol and seed, not of
   a weld. It moves to SplitAssignment. The paper split becomes protocol `paper`.
2. **Move `telemetry[]` out of the episode** into the sensor stream file it
   came from (or a Parquet copy referenced in `files`). The episode stays small,
   and 4,040 episodes can be indexed in one table.
3. **Add `files[*].sha256`** and container facts, so every derived table can
   prove which recording it came from.
4. **Rename `timeline.clock_maps` to `timeline_refs`** and drop the episode-level
   `clock_alignment_verified` flag. Verification belongs to a Timeline, and an
   episode can have several Timelines over its life.
5. **Use one episode ID everywhere.** Clock maps currently set `episode_id` to
   `SUBDIRS`, while `episode_export` uses `intel-<stem>-<hash>`. Clock maps
   should carry both `episode_id` and `source_key`.

### Validation (run on the full manifest before anything else)

- 4,040 unique `source_key`, 4,040 unique `episode_id`, 236 sessions.
- Exactly one category per session (`session_resplit` already assumes this).
- Every referenced file exists in GCS, and its SHA-256 is recorded.
- **Duplicate recordings across sessions** (finding A): compare file hashes for
  episodes that share a `sample_stem`.

**Finding A.** 20 sample stems appear twice, all in the two `overlap_1_03-22-23`
sessions (`_BSK46` and `_Fe410`). Some pairs are in VAL and TEST of the paper
split. If the two copies are the same recording, they leak across splits, and
one of each pair has to be dropped or both merged before any split is built.
The two sessions also record different recipes (BSK46 at 240 A, Fe410 at
230 A), so a duplicate would also mean one recipe label is wrong, which matters
for E00.
If they are different welds that happen to share a stem, nothing changes except
that the stem is not a key. This check needs file hashes, so it runs with the
manifest build.

---

## 2. SplitAssignment

| Field | Notes |
|---|---|
| `protocol` | `paper` or `session` |
| `seed` | `null` for `paper`; 0–4 for `session` (7 is kept as a reference run) |
| `session_id` | Key for `session`. Every episode of a session gets the same split. |
| `episode_id` | Present for `paper`, which is defined per weld |
| `split` | `TRAIN`, `VALIDATION`, `TEST` |
| `split_version`, `manifest_sha256`, `code_commit` | Provenance |

Rules, from the evaluation contract: TRAIN holds Good welds only. Fitted
preprocessing (normalization, PCA, thresholds) is fitted on TRAIN per protocol
and seed, and stored with that run, never in an embedding table. Splits are
joined at training time. **No window, embedding or feature table carries a
split column**, so the same features serve every seed.

Validation: under `session`, no `session_id` appears in two splits. With
finding A resolved, no recording appears in two splits.

Every result also reports E00 (recipe-only) and the recipe-matched subset
(Lack of Fusion and Warping against Good welds with the same `recipe_id`).
`recipe_id` in the episode makes that join exact.

---

## 3. Timeline: clock alignment (pipeline step 2)

A Timeline places each stream of one episode on one reference clock. It wraps
a clock map (`contract/clock-map.schema.json`) and its review. It does not
replace them.

### Reference clock

**The sensor CSV**: `t_ref = 0` at the first CSV row, in seconds. It is the
only stream with wall-clock timestamps. Its timing resolution is about 0.11 s
(~9 Hz, with gaps alternating 0.100/0.116 s). The timezone is unknown and is
not needed, because nothing is compared across welds by wall-clock time.

The arc-on time is **not** the origin. Arc boundaries are evidence used to fit a
map, not ground truth (see below).

### Fields

| Field | Notes |
|---|---|
| `timeline_id` | `<episode_id>:tl-<sha256(clock map)[:8]>` |
| `episode_id`, `clock_map_uri`, `clock_map_sha256`, `review_uri`, `review_sha256` | Links |
| `method_version` | e.g. `clocksync-1.0.0` |
| `reference` | `sensor_csv` |
| `status` | `approved` only with a matching human review; otherwise `candidate` or `rejected`. Per stream and overall. |
| Per stream: `scale`, `offset_s` | `t_ref = scale * t_stream + offset_s` |
| Per stream: `offset_interval_s` | `[low, high]` from the boundary intervals |
| Per stream: `drift` | Fixed vs two-point scale, its half-width, interior-window count. `null` where not observable |
| Per stream: `capture_span_ref_s` | Where the file starts and ends on the reference clock. Audio usually starts 1–2.7 s before the sensor log. |
| Per stream: `latency` | See below |
| Per stream: `holdout_residuals[]` | Arc-off and any interior hold-outs, each with an interval |
| `alignment_uncertainty_s` | One number per stream for downstream use: max of the half-width of `offset_interval_s`, the absolute hold-out residual, and the sensor period (0.116 s) |

### What the arc-boundary detections can and cannot tell us

- They are **detections with intervals**, made by a threshold on current,
  brightness and loudness. They were tuned on the same 15 welds they were
  reported on. They are treated as evidence for fitting and testing a map, never
  as event labels.
- Arc-on is used to fit the offset, so it is not an independent test. Arc-off is
  the hold-out. A defect can move a stream's apparent boundary (burnthrough
  darkens the arc ~1.2 s before current stops), so a rejection is often a
  correct physical observation, not a broken clock.
- **Latency is not identifiable from these data alone.** Arc boundaries give
  the *relative* offset between streams, which already includes any recording
  latency. A constant latency in one stream (for example, a camera that buffers)
  is indistinguishable from a clock offset. So `latency` is recorded as
  `{"value_s": null, "identifiable": false, "absorbed_into_offset": true}` unless a
  separate sync event (a flash, a clap, a trigger line) exists. Physical delays
  between modalities (light vs current) are also absorbed. This is why
  `alignment_uncertainty_s` matters more than the point offset.
- **Drift** inside a weld is only checked at arc-off, plus sparse interior
  windows. A non-linear error that cancels by arc-off would not be seen. The
  31 fps header mislabel is modelled as a fixed scale and tested on all welds in
  the full clocksync run.

### Gate

| Use | Requires |
|---|---|
| Weld-level score or feature fusion (stage 2) | No Timeline |
| Single-modality window models, MIL | A Window index, on the stream's own clock if no Timeline is approved |
| Window-level cross-modal fusion, attention (stage 3) | All involved streams `approved`, and `alignment_uncertainty_s` below a stated fraction of the window hop (proposal: ≤ 0.25 s for a 0.5 s hop) |
| Temporal localization evaluation (step 7) | An approved Timeline for the stream the annotator did *not* use; the onset tolerance is at least `alignment_uncertainty_s` |

---

## 4. Window index (pipeline step 3)

A Window is a time interval on a Timeline. It records which native samples of
each modality fall inside it. It does not resample anything.

### Window spec

| Field | Value for the first index |
|---|---|
| `window_spec_id` | `w1000-h500` |
| `width_s`, `hop_s` | 1.0, 0.5 (50% overlap) |
| `grid_origin_ref_s` | 0.0 (first sensor row). Window `k` covers `[k * hop, k * hop + width)`. `k` can be negative. |
| `extent` | The union of all streams' `capture_span_ref_s`, so audio before the sensor log is kept |

### Window table (Parquet, one row per window × modality)

| Field | Notes |
|---|---|
| `window_id` | `<timeline_id>:<window_spec_id>:<k>`, e.g. `intel-MM-DD-YY-NNNN-CC-3f9a...:tl-1c2d...:w1000-h500:+0042` |
| `episode_id`, `timeline_id`, `window_spec_id`, `k` | Keys |
| `t_start_ref_s`, `t_end_ref_s` | On the reference clock |
| `modality` | `sensors`, `video`, `audio` |
| `clock` | `reference` (mapped through an approved or candidate Timeline) or `stream_local` (no usable map; window drawn on the stream's own clock) |
| `t_start_stream_s`, `t_end_stream_s` | The window mapped back onto the stream's own clock |
| `native_rate_hz` | Sensors ~8.6 (irregular), video 30 (assumed capture rate), audio 16,000 |
| `first_index`, `end_index` | Native sample or frame indices, half-open |
| `n_expected`, `n_observed` | Expected from the nominal rate, observed in the file |
| `coverage` | `n_observed / n_expected`, 0–1 |
| `missing_reason` | `null`, `outside_capture`, `partial_capture`, `sensor_gap` (a gap > 2× median), `duplicate_frames`, `decode_error` |
| `alignment_status`, `alignment_uncertainty_s` | Copied from the Timeline for this stream |
| `region_hint` | `pre_arc`, `arc`, `post_arc`, `boundary` from the *candidate* arc detections. **A hint for sampling and plots, not a label.** |

Windows with no observations for a modality are kept, with `coverage = 0` and
a `missing_reason`. A model chooses how to handle them. The index never drops
them silently.

Size: a weld is about 35–38 s, so about 75 windows. The full dataset is about
300,000 windows per modality.

---

## 5. Embeddings and features (pipeline step 4)

One table per **run** (`embedding_run_id`), so encoders can be compared on the
same windows.

### Embedding run (one JSON record)

| Field | Notes |
|---|---|
| `embedding_run_id` | e.g. `video-videomae-base-k400-w1000-h500-v1` |
| `modality`, `encoder` | `video`: `videomae-*`, `vjepa-*`. `audio`: `beats-*` |
| `checkpoint` | Hugging Face repo and revision, or SHA-256 of the weights |
| `window_spec_id`, `window_index_sha256` | Which windows |
| `preprocessing` | Frame sampling (e.g. 16 of the ~30 frames in a 1 s window), crop and resize, audio resampling (none; the files are already 16 kHz), normalization constants from the encoder, not from our data |
| `pooling` | How the encoder output becomes one vector (e.g. mean of patch tokens) |
| `dim`, `dtype` | e.g. 768, float16 |
| `frozen` | `true`. Nothing is fitted on our data at this step, so the table is split-independent |
| `code_commit`, `compute`, `created` | Provenance |

### Embedding table (Parquet)

`window_id`, `episode_id`, `embedding_run_id`, `input_span_stream_s`,
`coverage`, `vector`. Weld-level vectors go in a separate table keyed by
`episode_id` with `pooling_over_windows` (mean, attention-free max, etc.).

### Electrical features stay separate

The electrical baseline is not an embedding. It is a **feature set**
(`feature_set_id`, e.g. `electrical-stats-v1`, `electrical-stft-v1`) with
named columns (mean, std, percentiles of current and voltage, FFT / STFT band
energies) at window and weld level. Same keys, separate table, so it can never
be silently concatenated into a learned embedding. FFT / STFT features of audio
are also a feature set, so they can be compared directly with BEATs.

---

## 6. Predictions (pipeline steps 5 and 6)

| Field | Notes |
|---|---|
| `prediction_run_id` | Links to the MLflow parent run |
| `experiment_id` | `E00`…`E09` |
| `protocol`, `seed` | Split used |
| `level` | `weld` or `window` |
| `episode_id`, `window_id` | `window_id` null for weld level |
| `split` | Copied from SplitAssignment for convenience |
| `score` | Higher means more likely defective |
| `inputs` | Embedding runs or feature sets used |

Private (they hold sample IDs). MLflow gets aggregates only.

**Late fusion (step 6)** reads weld-level Predictions for the *same*
`(protocol, seed)` from each single-modality run, and fits its weights on
VALIDATION only. **Window-level feature fusion** reads Embeddings joined on
`window_id`, and passes through the gate in section 3.

---

## 7. AnnotationInterval (pipeline step 7)

Temporal defect labels live here, outside the episode. Adding or changing them
never touches `episode_id`.

### Annotation set

| Field | Notes |
|---|---|
| `annotation_set_id` | e.g. `expert-v1` |
| `protocol` | The written guideline the reviewers followed, by version |
| `source_kind` | `expert`, `expert_adjudicated`, or `model_proposed`. **Model-proposed intervals (high-attention windows, arc-boundary detections) are never evaluated as ground truth.** |
| `annotators`, `created` | Who and when |

### Interval table

| Field | Notes |
|---|---|
| `annotation_id` | Unique |
| `annotation_set_id`, `episode_id` | Keys |
| `defect_type` | From the manifest categories, plus `none_visible` and `uncertain` |
| `annotated_stream` | The stream the reviewer looked at (`video`, `audio`, `sensors`, `post_weld_image`) |
| `t_start_stream_s`, `t_end_stream_s` | **On that stream's own clock**, e.g. from video frame numbers |
| `start_uncertainty_s`, `end_uncertainty_s` | The reviewer's own estimate |
| `confidence` | 1–3 |
| `review_status` | `draft`, `reviewed`, `adjudicated` |
| `annotator`, `reviewer`, `notes` | |

Intervals are stored on the stream clock the reviewer used. They are mapped to
the reference clock through a Timeline only when used. So when a clock map is
replaced, the annotations do not have to be redone.

### Window labels are a derived view

`window_labels(annotation_set_id, timeline_id, window_spec_id, min_overlap)`
gives, for each window, the overlap fraction with each annotated interval and a
label at the chosen threshold. It is computed on demand and cached with those
four inputs in its name.

### Evaluation

Onset and offset error (seconds), interval IoU, and event-level precision and
recall at a tolerance that is never smaller than `alignment_uncertainty_s` for
the streams involved. Results are reported per defect type, on TEST sessions
only, next to the weld-level AUC and E00.

---

## 8. Later: state estimates (stage 4)

A Kalman or similar estimator works at the native sensor rate, not on windows.
Its output table is keyed `(timeline_id, t_ref_s)` with `state_estimator_id`,
the state vector and its covariance. It joins to windows by time. It is listed
here so it gets a key, not because it is planned before stage 4.

---

## Open decisions

1. **Episode v2.0.0.** Remove `split`, move `telemetry` out, and add file hashes
   (section 1). Recommended. It changes `episode_export.py` and the schema.
2. **Finding A.** Check the 20 duplicate stems in the `overlap_1` sessions by file
   hash before any split is built.
3. **Window extent.** The whole capture (recommended, with `region_hint`), or arc
   only. The full grid is about 300,000 windows per modality. For video that is
   well over the ~$25 Modal budget, so the first video embedding run should cover
   `region_hint = arc` windows of a fixed subset that keeps every session.
4. **Cross-modal gate.** `alignment_uncertainty_s ≤ 0.25 s` for the 0.5 s hop is
   a proposal. The full clocksync run will show how many welds pass it.
5. **Annotation protocol.** Who reviews, on which stream, and how disagreements
   are resolved. This can wait until step 7, but the table above does not.
