"""E04: frozen BEATs embeddings for every Intel weld's audio windows, on Modal GPUs.

    .venv/bin/modal run scripts/modal_beats_features.py --limit 4          # smoke test
    .venv/bin/modal run scripts/modal_beats_features.py --shards 4         # everything not yet done
    .venv/bin/modal run scripts/modal_beats_features.py --assemble-only
    PYTHONPATH=src python scripts/e05_electrical_baseline.py evaluate \\
        $P/contract/episodes.v2.0.0.jsonl $P/contract/splits.v2.0.0.jsonl.gz \\
        $P/features/beats-iter3p-as2m-v1 --experiment E04

Encoder: BEATs iter3+ (AS2M), pretrained and not fine-tuned (microsoft/unilm,
arXiv 2212.09058, MIT). Microsoft publishes it only as a OneDrive link, which
cannot be fetched by a script, so the image takes the byte-identical copy that
two independent Hugging Face uploads hold (same LFS SHA-256) and checks that
hash. It is loaded with ``torch.load(weights_only=True)``, so no pickled code
runs. Model code is microsoft/unilm at a pinned commit.

Windows are the audio rows of the same window index as audio-stats-v1
(contract-full-v2), so E04 and E03b compare on identical windows. A window
vector is the mean of BEATs' output tokens over its 1 s of audio; a weld vector
is the mean of its ``arc`` window vectors. Per-weld results are appended to
~/weldops-private/intel/features/<feature set>/results.jsonl (rerunning skips
welds already there). Signed URLs go on stdin, never in env, args or logs.
Embeddings return through an ephemeral Modal Volume that is deleted when the run
ends (stdout drops lines above Modal's rate limit). No media is uploaded.
"""

import base64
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
from weldfusion import tracking  # noqa: E402

FEATURE_SET_ID = "beats-iter3p-as2m-v1"
UNILM_COMMIT = "732d834db70ee0fc3886b4bcbcfb4ce7fb829be2"
CKPT_URL = ("https://huggingface.co/datasets/Bencr/beats-checkpoints/resolve/"
            "082fb1849d55bef1ee52ee8d8910b3adc69d4bc8/BEATs_iter3_plus_AS2M.pt")
CKPT_SHA256 = "d43cbfad4d7b56381c061d7a24774f908d4d94c72961f6eb1d9090ff18cd8d34"
GPU = "any"  # T4, L4 or A10G: whichever is free; L4 alone sat queued >10 min

P = Path.home() / "weldops-private" / "intel"
EPISODES = P / "contract" / "episodes.v2.0.0.jsonl"
WINDOWS = P / "contract-full-v2" / "windows.w1000-h500.v2.0.0.jsonl.gz"
OUT = P / "features" / FEATURE_SET_ID
RESULTS = OUT / "results.jsonl"

raw = "https://raw.githubusercontent.com/microsoft/unilm/{}/beats/".format(UNILM_COMMIT)
app = modal.App("weldops-intel-beats-features")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1", "curl")
    .pip_install("numpy>=1.26,<3", "soundfile>=0.12", "torch==2.5.1", "torchaudio==2.5.1")
    .run_commands(
        "mkdir -p /opt/beats",
        *["curl -fsSL {}{} -o /opt/beats/{}".format(raw, f, f)
          for f in ("BEATs.py", "backbone.py", "modules.py")],
        "curl -fsSL {} -o /opt/beats/BEATs_iter3_plus_AS2M.pt".format(CKPT_URL),
        "echo '{}  /opt/beats/BEATs_iter3_plus_AS2M.pt' | sha256sum -c -".format(CKPT_SHA256),
    )
    .add_local_file(str(ROOT / "scripts" / "beats_features_worker.py"),
                    "/opt/beats_features_worker.py", copy=True)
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
    return {json.loads(l)["episode_id"] for l in RESULTS.open() if '"ok": true' in l[:200]}


def run_shard(index, jobs, lock, counts, volume):
    """One GPU sandbox. Embeddings come back through ``volume`` (read after the
    sandbox exits, when its writes are committed); stdout carries only small
    per-weld status lines."""
    sandbox = modal.Sandbox.create("python", "/opt/beats_features_worker.py", app=app, image=image,
                                   gpu=GPU, cpu=4, memory=16384, timeout=4 * 3600,
                                   volumes={"/out": volume})
    pending = []
    try:
        payload = json.dumps({"jobs": jobs}).encode()
        for i in range(0, len(payload), 256 * 1024):
            sandbox.stdin.write(payload[i:i + 256 * 1024])
            sandbox.stdin.drain()
        sandbox.stdin.write_eof()
        sandbox.stdin.drain()
        for line in sandbox.stdout:
            if line.startswith("{"):
                pending.append(json.loads(line))
                if len(pending) % 250 == 0:
                    print("[shard {}] {} embedded".format(index, len(pending)), flush=True)
        sandbox.wait()
        if sandbox.returncode != 0:
            tail = [l for l in sandbox.stderr.read().splitlines() if l.strip()][-5:]
            print("[shard {}] worker exit {}: {}".format(index, sandbox.returncode, " | ".join(tail)), flush=True)
    finally:
        sandbox.terminate()
    for record in pending:
        if record.get("ok"):
            name = record.pop("file")
            try:
                data = b"".join(volume.read_file(name))
            except Exception as error:  # noqa: BLE001 - reported per weld, rerun picks it up
                data = None
                print("[shard {}] read failed: {}".format(index, type(error).__name__), flush=True)
            if data is None or len(data) != 2 * record["n"] * record["dim"]:
                record = {"episode_id": record["episode_id"], "ok": False,
                          "error": "embedding file unreadable or wrong size"}
            else:
                record["x"] = base64.b64encode(data).decode()
        with lock:
            with RESULTS.open("a") as f:
                f.write(json.dumps(record) + "\n")
            counts["ok" if record["ok"] else "failed"] += 1
    print("[shard {}] stored {}; totals {}".format(index, len(pending), dict(counts)), flush=True)
    if len(pending) < len(jobs):
        print("[shard {}] {} welds returned nothing (rerun to retry)".format(
            index, len(jobs) - len(pending)), flush=True)


def assemble():
    import numpy as np
    wins = audio_windows()
    weld_ids, weld_x, win_ids, win_ep, win_region, win_x = [], [], [], [], [], []
    seen = set()
    for line in RESULTS.open():
        r = json.loads(line)
        if not r["ok"] or r["episode_id"] in seen:
            continue
        seen.add(r["episode_id"])
        eid = r["episode_id"]
        x = np.frombuffer(base64.b64decode(r["x"]), dtype=np.float16).reshape(r["n"], r["dim"])
        valid = np.array(r["valid"], dtype=bool)
        ws = wins[eid]
        assert len(ws) == r["n"], eid
        arc = np.array([w["region_hint"] == "arc" for w in ws]) & valid
        weld_ids.append(eid)
        weld_x.append(x[arc].astype(np.float32).mean(0) if arc.any()
                      else np.full(r["dim"], np.nan, dtype=np.float32))
        for w, v, ok in zip(ws, x, valid):
            if ok:
                win_ids.append(w["window_id"])
                win_ep.append(eid)
                win_region.append(str(w["region_hint"]))
                win_x.append(v)
    dim = len(weld_x[0])
    names = np.array(["beats_{:03d}".format(i) for i in range(dim)])
    np.savez_compressed(OUT / "weld.npz", episode_id=np.array(weld_ids),
                        x=np.array(weld_x, dtype=np.float32), names=names)
    np.savez_compressed(OUT / "window.npz", window_id=np.array(win_ids), episode_id=np.array(win_ep),
                        region_hint=np.array(win_region), x=np.array(win_x, dtype=np.float16), names=names)
    git = tracking.git_state()
    for level in ("weld", "window"):
        run = {"embedding_run_id": "audio-{}-{}-w1000-h500".format(FEATURE_SET_ID, level),
               "kind": "embedding", "modality": "audio", "encoder": "beats-iter3plus-as2m",
               "feature_set_id": FEATURE_SET_ID,
               "checkpoint": {"source": "microsoft/unilm BEATs_iter3_plus_AS2M.pt (pretrained, not fine-tuned)",
                              "copy": CKPT_URL, "sha256": CKPT_SHA256, "code": "microsoft/unilm@" + UNILM_COMMIT},
               "window_spec_id": "w1000-h500", "window_index_sha256": tracking.sha256(WINDOWS),
               "preprocessing": {"level": level, "resampling": "none (16 kHz)",
                                 "input": "window samples [first_index, end_index), zero-padded to 1 s with mask",
                                 "fbank": "BEATs default (128 mel, 25/10 ms, mean 15.41663, std 6.55582)",
                                 "min_samples": 4000},
               "pooling": ("mean of output tokens per window" if level == "window"
                           else "mean of output tokens per window, then mean over arc windows"),
               "dim": dim, "dtype": "float32" if level == "weld" else "float16", "frozen": True,
               "code_commit": git["git_commit"] + ("+dirty" if git["git_dirty"] == "True" else ""),
               "compute": "modal-" + GPU, "created": date.today().isoformat()}
        (OUT / "run.{}.json".format(level)).write_text(json.dumps(run, indent=2) + "\n")
    print("assembled {} welds ({} without arc windows), {} windows".format(
        len(weld_ids), int(sum(np.isnan(v).all() for v in weld_x)), len(win_ids)))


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
            urls = base.sign_all(sorted(set(keys.values())), duration="6h")
            jobs = [{"episode_id": e, "url": urls[keys[e]],
                     "windows": [[w["first_index"], w["end_index"]] for w in wins[e]]} for e in todo]
            lock, counts = threading.Lock(), {"ok": 0, "failed": 0}
            with modal.Volume.ephemeral() as volume, ThreadPoolExecutor(shards) as pool:
                list(pool.map(lambda a: run_shard(a[0], a[1], lock, counts, volume),
                              enumerate([jobs[i::shards] for i in range(shards)])))
            print("done: {ok} ok, {failed} failed".format(**counts), flush=True)
    if done_ids() and (assemble_only or not limit):
        assemble()
