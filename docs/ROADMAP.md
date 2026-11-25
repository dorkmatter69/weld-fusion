# WeldOps research roadmap

Adopted 2026-11-23. One rule governs every stage: **a new architectural stage
must show measurable value over the previous one**, under the evaluation
contract in [EVALUATION_CONTRACT.md](EVALUATION_CONTRACT.md).

The work splits into three research problems with different data and
evaluation needs:

1. **Process understanding:** can we recognize and predict welding abnormalities?
2. **Multimodal reasoning:** does combining modalities improve that understanding?
3. **Process control:** can we intervene and improve the weld's outcome?

## Stages

| Stage | Scope | Exit criterion |
|---|---|---|
| 0. Data and evaluation contract | Curation, session-separated splits, label definitions, multi-seed protocol, recipe-only baseline (E00) | Fixed protocol and reproducible baselines |
| 1a. Visual | SlowFast baseline, then frozen VideoMAE / V-JEPA features | Compare with 0.898 on the paper split; report the session split |
| 1b. Acoustic | Paper autoencoder, then BEATs / AudioMAE | Improve on the 0.67 released-audio baseline |
| 1c. Electrical | Per-weld statistics, Isolation Forest / autoencoder, optional time-series models | Show whether electrical features add predictive value |
| 2. Late fusion | Combine independent weld-level scores | Beat the strongest single modality on the session split |
| 3. Temporal fusion | Validated synchronization, frozen encoders, cross-modal attention | Show value from temporal relationships, not only from combining scores |
| 4. Intervention and control | Detect drift, recommend an adjustment, execute under constraints, measure the result | Improvement in controlled experiments or validated simulation |
| 5. VLA and robotic execution | Robot demonstrations, action-conditioned learning, closed-loop policies | Validated observation-to-action performance with safety constraints |

Stages 1a, 1b and 1c run in parallel. Every stage 1 model must also beat
E00, the recipe-only baseline (see the evaluation contract).

## Pipeline (added 2026-11-25)

The data path that stages 0–3 run on. Its tables and keys are defined in
[DATA_CONTRACT.md](DATA_CONTRACT.md): WeldEpisode → Timeline → Window →
Embedding, with expert annotations in a separate table so they never change
an episode's identity.

| Step | Work | Contract | Stage / experiments | Done when |
|---|---|---|---|---|
| 1. Finalize the WeldEpisode manifest | Category, recipe, session, source files with hashes, timestamp metadata, provenance. Resolve the 20 duplicate `overlap_1` stems | §1, §2 | 0 | 4,040 validated episodes; splits rebuilt from them |
| 2. Validate clock alignment | Reference clock (sensor CSV), offsets, drift, latency (recorded as not identifiable without a sync event), uncertainty. Arc-boundary detections are evidence, not ground truth | §3 | 0, and the gate for 3 | Full clocksync run, reviewed cohort, pass rate by category and fps group |
| 3. Common window index | 1 s windows, 50% overlap, native rates kept, missing observations recorded | §4 | 0 | Window index for every episode; per-modality coverage report |
| 4. Independent embeddings | VideoMAE vs V-JEPA (video), BEATs vs FFT/STFT features (audio), electrical feature sets kept separate | §5 | 1a, 1b, 1c (E02, E02b, E04, E05) | Frozen embedding runs on a budgeted subset that keeps every session |
| 5. Independent classifiers | One model per modality on the same session splits, seeds 0–4, with E00 and the recipe-matched test beside each | §2, §6 | 1a–1c (E01–E06) | Each modality's result against E00 |
| 6. Late fusion | Weld-level prediction fusion first (E07), then window-level feature fusion (E07b) | §6, §3 gate | 2, then early 3 | E07 beats the best single modality; E07b beats E07 |
| 7. Temporal localization | Expert-reviewed defect intervals; evaluate predicted start and end | §7 | Localization milestone | Onset/offset error and interval IoU on TEST sessions |

Step 2 gates the window-level fusion in step 6, not weld-level fusion. Steps 4
and 5 can start on stream-local windows before any clock map is approved.

## Levels of supervision

The Intel labels are weld-level. They do not say when a defect began.

| Supervision | What the model learns |
|---|---|
| Weld-level | Is this weld defective? |
| Segment-level | Which segment is defective? |
| Window-level | Which time window contains abnormal behaviour? |
| Event-level | When did the abnormal event begin and end? |
| Action-level | What intervention was taken, and what happened afterward? |

Weld-level labels are not event-level ground truth. **Temporal localization is
its own milestone**, between stages 2 and 3. Multiple-instance learning
(`Y_weld = f(z_1, …, z_n)` over a weld's windows) is a candidate intermediate
method. High-attention windows are hypotheses, not verified localization, until
they are checked against temporally annotated examples.

## Synchronization by fusion level

| Fusion approach | Needs a precise shared clock? |
|---|---|
| Weld-level score fusion | No |
| Weld-level feature fusion | Not necessarily |
| Segment-level fusion | Needs corresponding segments |
| Window-level cross-attention | Yes, or a validated temporal association |
| Event-level causal analysis | Yes, with quantified uncertainty |

Stage 2 does not wait for the clock problem. Stage 3 does. The current Intel
arc boundaries and clock maps are provisional event anchors, not a validated
shared clock (see [CLOCK_SYNC.md](CLOCK_SYNC.md)).

## Intervention evidence

Testing a recommendation against held-out historical welds cannot show that the
intervention helps. Control needs data of the form
`(process state, intervention) → new process state → weld outcome`, from
parameter-change logs, controlled experiments or simulated interventions. The
MuJoCo / MockPLC environment can develop and test control logic, but its
physics must be validated before any claim of real-world process improvement.
The Intel dataset has no intervention data.

## Experiment matrix

| ID | Input | Model | Question |
|---|---|---|---|
| E00 | Manifest recipe parameters only | Nearest Good recipe; random forest | How much can recording conditions alone explain? |
| E01 | Video | SlowFast | Reproduce the paper baseline |
| E02 | Video | Frozen VideoMAE | Do pretrained features help? |
| E02b | Video | Frozen V-JEPA | Does a predictive video encoder beat VideoMAE? |
| E03 | Audio | Paper autoencoder | Reproduce the audio baseline |
| E04 | Audio | BEATs | Do pretrained acoustic features help? |
| E05 | Sensors | Statistical features + Isolation Forest | Is there electrical anomaly information? |
| E06 | Sensors | Time-series baseline | Does temporal modelling add value? |
| E07 | Video + audio + sensors | Late fusion | Does multimodal information improve classification? |
| E07b | Video + audio + sensors | Window-level feature fusion | Does fusing per-window features beat fusing weld-level scores? |
| E08 | Video + audio | Temporal fusion | Do aligned temporal relationships add value? |
| E09 | Process telemetry + interventions | Control model | Can we improve process outcomes? |

## Products

- **WeldOps Intelligence** (stages 0–3), *understand*: multimodal dataset,
  defect classification, anomaly detection, temporal localization, fusion.
- **WeldOps Control** (stage 4), *intervene*: process-state estimation,
  parameter recommendations, digital-twin experiments, feedback control,
  outcome verification.
- **WeldOps Robotics** (stage 5), *execute*: demonstrations,
  action-conditioned models, VLA policies, sim-to-real, safe execution.

Data infrastructure follows the same order: observational data first,
intervention data second, demonstration data third.

## Immediate priorities

1. Complete the evaluation contract and multi-seed runs.
2. Run video, audio and electrical experiments independently and in parallel.
3. Establish whether late fusion improves session-separated performance.
4. Investigate temporal localization and synchronization before cross-modal attention.
5. Build an intervention dataset, first through controlled simulation, later
   through physical welding experiments.

## Compute budget

Modal credit is about $25. The full stride-one SlowFast export is about 36
A10G-hours, and VideoMAE / V-JEPA features cost at least as much. Neither fits.
Options for E01/E02: a coarser window stride (stride 8 is about 8× cheaper), a
fixed subset that keeps every session, or more credit. Audio (E03/E04) and
sensors (E05/E06) are cheap. Sensors run on CPU.
