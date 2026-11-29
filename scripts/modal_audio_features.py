"""Feature set ``audio-stats-v1`` for every Intel weld, in parallel Modal CPU Sandboxes (E03b).

    .venv/bin/modal run scripts/modal_audio_features.py --limit 4     # smoke test
    .venv/bin/modal run scripts/modal_audio_features.py --shards 16   # everything not yet done

Reads the audio rows of the window index, signs a GET URL per FLAC under
gs://<weldops-data>/staged/intel-welding/ and sends it on stdin, never in env, args or
logs. Results are appended to ~/weldops-private/intel/features/audio-stats-v1/results.jsonl
(rerunning skips welds already there); ``--assemble`` then writes weld.npz, window.npz
and the two feature-run records. No media or derived data is uploaded.
"""

import gzip
import json
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import modal

import modal_audio_baseline as base

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from weldfusion import audio_features as af  # noqa: E402
from weldfusion import tracking  # noqa: E402

P = Path.home() / "weldops-private" / "intel"
EPISODES = P / "contract" / "episodes.v2.0.0.jsonl"
WINDOWS = P / "contract-full-v2" / "windows.w1000-h500.v2.0.0.jsonl.gz"
OUT = P / "features" / af.FEATURE_SET_ID
RESULTS = OUT / "results.jsonl"

app = modal.App("weldops-intel-audio-features")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1")
    .pip_install("numpy>=1.26,<3", "soundfile>=0.12")
    .add_local_dir(str(ROOT / "src" / "weldfusion"), "/opt/weldfusion", copy=True,
                   ignore=["**/__pycache__/**"])
    .add_local_file(str(ROOT / "scripts" / "audio_features_worker.py"),
                    "/opt/audio_features_worker.py", copy=True)
)


def audio_windows():
    out = defaultdict(list)
    with gzip.open(WINDOWS, "rt") as f:
        for line in f:
            w = json.loads(line)
            if w["modality"] == "audio":
                out[w["episode_id"]].append(w)
    return out


def done_ids():
    if not RESULTS.exists():
        return set()
    return {json.loads(l)["episode_id"] for l in RESULTS.open() if '"ok": true' in l}


def run_shard(index, jobs, lock, counts):
    sandbox = modal.Sandbox.create("python", "/opt/audio_features_worker.py", app=app, image=image,
                                   cpu=4, memory=4096, timeout=4 * 3600, env={"PYTHONPATH": "/opt"})
    try:
        payload = json.dumps({"jobs": jobs}).encode()
        for i in range(0, len(payload), 256 * 1024):
            sandbox.stdin.write(payload[i:i + 256 * 1024])
            sandbox.stdin.drain()
        sandbox.stdin.write_eof()
        sandbox.stdin.drain()
        for line in sandbox.stdout:
            if not line.startswith("{"):
                continue
            record = json.loads(line)
            with lock:
                with RESULTS.open("a") as f:
                    f.write(json.dumps(record) + "\n")
                counts["ok" if record["ok"] else "failed"] += 1
                done = counts["ok"] + counts["failed"]
                if not record["ok"] or done % 250 == 0:
                    print("[shard {}] {} done; ok={} {}".format(index, done, record["ok"],
                          record.get("error", "")), flush=True)
        sandbox.wait()
        if sandbox.returncode != 0:
            tail = [l for l in sandbox.stderr.read().splitlines() if l.strip()][-3:]
            print("[shard {}] worker exit {}: {}".format(index, sandbox.returncode, " | ".join(tail)), flush=True)
    finally:
        sandbox.terminate()


def assemble():
    import numpy as np
    episodes = {json.loads(l)["episode_id"]: json.loads(l) for l in EPISODES.open()}
    wins = audio_windows()
    records = {}
    for line in RESULTS.open():
        r = json.loads(line)
        if r["ok"]:
            records[r["episode_id"]] = r
    weld_ids, weld_x, win_ids, win_ep, win_region, win_x = [], [], [], [], [], []
    nan = float("nan")
    for eid in sorted(records):
        r = records[eid]
        weld_ids.append(eid)
        weld_x.append([nan if v is None else v for v in r["weld"]])
        for w, v in zip(wins[eid], r["windows"]):
            win_ids.append(w["window_id"])
            win_ep.append(eid)
            win_region.append(str(w["region_hint"]))
            win_x.append([nan if x is None else x for x in v])
    np.savez_compressed(OUT / "weld.npz", episode_id=np.array(weld_ids), x=np.array(weld_x, dtype=np.float32),
                        names=np.array(af.weld_feature_names()))
    np.savez_compressed(OUT / "window.npz", window_id=np.array(win_ids), episode_id=np.array(win_ep),
                        region_hint=np.array(win_region), x=np.array(win_x, dtype=np.float32),
                        names=np.array(af.window_feature_names()))
    git = tracking.git_state()
    for level, names in (("weld", af.weld_feature_names()), ("window", af.window_feature_names())):
        run = {"embedding_run_id": f"audio-{af.FEATURE_SET_ID}-{level}-w1000-h500", "kind": "feature_set",
               "modality": "audio", "feature_set_id": af.FEATURE_SET_ID, "window_spec_id": "w1000-h500",
               "window_index_sha256": tracking.sha256(WINDOWS),
               "preprocessing": {"level": level, "frame": af.FRAME, "hop": af.HOP, "n_mels": af.N_MELS,
                                 "fmin_hz": af.FMIN_HZ, "window": "hann", "resampling": "none",
                                 "rows": ("frames centred inside audio arc windows" if level == "weld"
                                          else "frames centred inside [first_index, end_index)")},
               "pooling": "mean and std over frames", "dim": len(names), "dtype": "float32", "frozen": True,
               "code_commit": git["git_commit"] + ("+dirty" if git["git_dirty"] == "True" else ""),
               "compute": "modal", "created": date.today().isoformat()}
        (OUT / f"run.{level}.json").write_text(json.dumps(run, indent=2) + "\n")
    missing = len(episodes) - len(weld_ids)
    print("assembled {} welds, {} windows; {} welds missing".format(len(weld_ids), len(win_ids), missing))


@app.local_entrypoint()
def main(limit: int = 0, shards: int = 1, assemble_only: bool = False):
    OUT.mkdir(parents=True, exist_ok=True)
    if not assemble_only:
        episodes = {json.loads(l)["episode_id"]: json.loads(l) for l in EPISODES.open()}
        wins = audio_windows()
        have = done_ids()
        todo = [e for e in sorted(wins) if e not in have]
        todo = todo[:limit] if limit else todo
        print("{} welds with audio windows, {} done, {} to do in {} shard(s)".format(
            len(wins), len(have), len(todo), shards), flush=True)
        if todo:
            keys = {e: episodes[e]["files"]["audio"]["path"] for e in todo}
            urls = base.sign_all(sorted(set(keys.values())), duration="4h")
            jobs = [{"episode_id": e, "url": urls[keys[e]],
                     "windows": [[w["first_index"], w["end_index"], w["region_hint"] == "arc"]
                                 for w in wins[e]]} for e in todo]
            lock, counts = threading.Lock(), {"ok": 0, "failed": 0}
            with ThreadPoolExecutor(shards) as pool:
                list(pool.map(lambda a: run_shard(a[0], a[1], lock, counts),
                              enumerate([jobs[i::shards] for i in range(shards)])))
            print("done: {ok} ok, {failed} failed".format(**counts), flush=True)
    if len(done_ids()) and (assemble_only or not limit):
        assemble()
