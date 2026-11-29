# Clock synchronization (Stage A): per-weld clock maps

Each Intel weld has three independent clocks: the AVI's first frame, the FLAC's
first sample, and the CSV's first Date/Time row. `weldfusion.clocksync` writes
a versioned **clock map** for each weld. The map places video and audio on the
sensor clock with uncertainty, held-out evidence and provenance. Recordings
are never rewritten. A map is never trusted until a human review approves it.

```bash
PYTHONPATH=src python -m weldfusion.clocksync build SAMPLE_ROOT OUT_DIR       # one map per weld + summary.json
PYTHONPATH=src python -m weldfusion.clocksync review MAP.json --reviewer NAME --decision approved
PYTHONPATH=src python -m weldfusion.episode_export SAMPLE pilot.json --clock-map MAP.json [--clock-review MAP.review.json]
.venv/bin/modal run scripts/modal_clocksync_batch.py --limit 4                 # all-weld run (CPU only)
```

## What the files actually contain

| Stream | Clock evidence | Consequence |
|---|---|---|
| CSV | Date/Time to the millisecond. Gaps alternate ~0.100/0.116 s (~9 Hz). Timezone unknown | Chosen as the reference. Sensor timing resolves no finer than ~0.11 s |
| AVI | MPEG-4 re-muxed by `Lavf56.36.100`. PTS are exactly `n/fps` on a `1/fps` timebase. Header is 30 or 31 fps | No capture timestamps. Frame timing has to be inferred from events |
| FLAC | 16 kHz mono, exactly 608,000 samples (38.000 s), or 25.000 s. No tags | A fixed-length capture window that starts ~1–2.7 s before the sensor log |

## The 693 ms pilot discrepancy

On the 15-weld local sample, every AVI with a 31 fps header shows a video arc
3.0–3.6% shorter than the sensor arc, which matches 30/31 = 0.968. Every
30 fps file agrees with the sensors to within 0.3%. The effective frame rate
(frames in the arc ÷ sensor arc duration) has a median of **30.04 fps for
31 fps-labelled files** (n = 5) and 30.10 fps for 30 fps files (n = 10).

On the pilot, the arc-off hold-out residual is **+0.810 s at the header's
31 fps** and **−0.033 s at 30 fps**. The discrepancy is explained by a
mislabelled frame rate, not by drift or dropped frames: the pilot has no
duplicate frames inside the arc. The full-dataset run will test this hypothesis
on every weld.

## Method (`clocksync-1.1.1`; 1.0.0 differs only in step 2)

`clocksync-1.1.1` changes only the smoothing kernel: it is now forced to an odd
length. In 1.1.0 the 0.2 s box was 6 video frames and 10 audio windows, and an
even-length box in `np.convolve(..., "same")` sits half a sample off centre. That
made every smoothed arc one sample too long, which biased the arc-off hold-out by
about -33 ms (video) and -20 ms (audio). The sensor current is not smoothed and
was unaffected.

1. **Boundaries as intervals.** Arc-on and arc-off are taken from sensor
   current, video brightness and audio log-RMS, each on its own clock. A single
   threshold sits halfway between the off-state floor (5th percentile) and the
   arc plateau's median. Video and audio are smoothed over 0.2 s first, so arc
   flicker doesn't split the arc. Dips shorter than 1.0 s (video) or 0.5 s
   (audio, sensor) stay inside it. Each boundary carries an
   `[earliest, latest]` interval.
2. **Arc-on is the first ignition (new in 1.1.0).** Many welds, most Spatter
   ones, open with a strike: 1-2 current rows and one (often dim) video frame,
   then ~0.5 s near the off state before the sustained arc. In 1.0.0, whether
   that gap survived each stream's merge rule and smoothing decided which onset
   a stream reported, so sensor arc-on was ~0.55 s late on most Spatter welds.
   Now every stream looks for a strike explicitly: a burst of at most 0.35 s,
   then at least 0.25 s whose mean stays within 30% of the floor, starting at
   most 1.5 s before the sustained arc. Arc-on is the strike's start (or the
   arc's start when there is none). Video is searched unsmoothed, since a strike
   is one frame. Bursts count above 15% of the floor-to-plateau range for
   current and video (true zero floor) and 50% for audio (noisy floor). The
   first ignition is the anchor because it is the onset all three streams can
   see: the microphone does not go quiet in the strike gap, so audio cannot
   locate the sustained-arc onset. On 96 development welds (30 Spatter) the
   Spatter arc-off pass rate went from 20% to 53% (video) and 33% to 57%
   (audio); a sustained-arc anchor fixed video but not audio. The strike and
   the sustained-arc onset are recorded in each stream's `boundaries` as
   `strike_s` and `sustained_arc_on_s` (evidence only).
3. **Fixed rate, offset from arc-on.** The scale is set before looking at the
   weld: for video it's header fps ÷ 30 (the capture-rate hypothesis above);
   for audio it's 1.0, since the sample count is exact. Only the offset is fitted.
4. **Arc-off is the independent hold-out.** A stream map is a `candidate`
   when its arc-off residual is within ±120 ms (one sensor period). Otherwise
   it's `rejected` with a stated reason.
5. **Interior windows are optional.** Where video brightness and audio RMS
   flicker correlate confidently (r ≥ 0.3, peak sharpness ≥ 1.3), the lag
   residuals are added as extra hold-outs. They're sparse. Sensor-current
   correlation with brightness or audio was tested and is unreliable at
   ~9 Hz, so it isn't used.

**Limitation:** with a fixed rate and two boundaries, drift *within* a weld is
only checked at its end. A non-linear clock error that cancels out by arc-off
would go unseen. The detector settings were chosen on the same 15 welds that
are reported below, so those welds aren't an independent test of the settings.

## The six tests in each map (`tests`)

| Test | Recorded |
|---|---|
| `arc_on` | Detected per stream. Used to fit, so not independent |
| `arc_off` | Video and audio hold-out residuals, and pass/fail |
| `drift` | Fixed vs two-point video scale, audio two-point scale, interior window count |
| `frame_accuracy` | Header fps, effective fps, residual at header vs 30 fps, duplicate frames in the arc |
| `audio_accuracy` | Sample rate, sample count, audio arc-off residual |
| `residuals` | All hold-outs with intervals, interior max, sensor resolution |

## Artifact, review and fusion gate

- Map files are `<stem>.clockmap.v1.0.0.json` (the file format version), following
  `contract/clock-map.schema.json`; `method_version` names the detector. A
  batch output folder holds one method version: 1.0.0 maps are in
  `clockmaps-full/`, 1.1.0 maps in `clockmaps-full-v2/`.
  They're written create-only and hold the SHA-256 of every input.
  `clock_alignment_verified` is always `false` in a map.
- `clocksync review` writes `<map>.review.json` (create-only). The review is
  bound to a canonical digest of the map, so editing the map invalidates it. A
  map whose hold-outs failed can't be approved.
- `WeldEpisode.timeline.clock_maps[]` references the map by URI and SHA-256.
  `clock_alignment_verified` becomes `true` only with a matching approval.
- `clock_evidence_from_map()` feeds the existing
  `multimodal_benchmark.fusion_gate`. Recorded-data aligned fusion stays
  blocked until a review approves the map.

## Run 1: 15 local welds (2026-11-21)

| | Video | Audio |
|---|---|---|
| Candidates | 8/15 | 9/15 |
| Both streams | 6/15 | |

The pilot passes on both streams (−33 ms / −20 ms). Rejections:

- **Burnthrough (video +1.16 s):** the brightness falls ~1.2 s before the
  current and audio stop, so the arc light changes physically as the plate
  burns through. The rejection is correct.
- **Spatter (video −0.83 s, plus two interior windows at −0.23 s):** a long dark
  spell near the end of the arc.
- **Lack of Fusion (audio −1.68 s):** the noise before and after the weld is
  close to arc level.
- **Porosity (audio −0.62 s)** and **Good 230 A fillet (audio −0.40 s, interior
  −0.45 s):** the audio arc-off is unclear.
- **Near the tolerance (0.17–0.22 s):** Overlap 225 A (video), Crater cracks
  (both), Convexity (audio) and Undercut (video). These need visual review in
  `explore.ipynb` section 10 before anyone loosens ±120 ms.

## Next

1. Review Run 1 maps visually and record decisions for a first approved cohort.
2. Run `scripts/modal_clocksync_batch.py` over all 4,040 welds. Check the
   effective-fps table by header group, and the rejection rate by category,
   since defects such as burnthrough may break the boundary assumption.
3. Stage B (associating frames, audio and sensor states on the shared clock)
   starts only from approved maps.
