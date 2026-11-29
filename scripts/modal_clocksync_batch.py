"""Clock maps for every Intel weld, in parallel Modal CPU Sandboxes.

    .venv/bin/modal run scripts/modal_clocksync_batch.py --limit 4     # smoke test
    .venv/bin/modal run scripts/modal_clocksync_batch.py --shards 16   # everything not yet mapped
    .venv/bin/modal run scripts/modal_clocksync_batch.py --out-name clockmaps-full-v2 --shards 16

Signs GET URLs for each weld's AVI, FLAC and CSV under
gs://<weldops-data>/staged/intel-welding/ (signer: read-only, that prefix) and
sends them on the Sandbox's stdin, never in env, args or logs. Clock maps are
written create-only to ~/weldops-private/intel/<out-name>/ (default clockmaps-full),
followed by summary.json. A folder holds one method version only: the run stops if
it finds maps there from another one. No media or derived data is uploaded.
"""

import csv
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

import modal_audio_baseline as base

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from weldfusion.clocksync import (  # noqa: E402
    CLOCK_MAP_VERSION, METHOD_VERSION, summarize, write_create_only)

PRIVATE = Path.home() / "weldops-private" / "intel"
OUT = PRIVATE / "clockmaps-full"  # set from --out-name in main()

app = modal.App("weldops-intel-clocksync")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1", "ffmpeg")
    .pip_install("numpy>=1.26,<3", "soundfile>=0.12", "opencv-python-headless>=4.8")
    .add_local_dir(str(ROOT / "src" / "weldfusion"), "/opt/weldfusion", copy=True,
                   ignore=["**/__pycache__/**"])
    .add_local_file(str(ROOT / "scripts" / "clocksync_batch_worker.py"),
                    "/opt/clocksync_batch_worker.py", copy=True)
)


def out_path(subdir):
    return OUT / subdir / "{}.clockmap.v{}.json".format(subdir.split("/")[-1], CLOCK_MAP_VERSION)


def run_shard(index, jobs, lock, counts):
    sandbox = modal.Sandbox.create("python", "/opt/clocksync_batch_worker.py", app=app,
                                   image=image, cpu=4, memory=8192, timeout=6 * 3600,
                                   env={"PYTHONPATH": "/opt"})
    try:
        payload = json.dumps({"jobs": jobs}).encode()
        for i in range(0, len(payload), 256 * 1024):  # Modal caps the stdin buffer
            sandbox.stdin.write(payload[i:i + 256 * 1024])
            sandbox.stdin.drain()
        sandbox.stdin.write_eof()
        sandbox.stdin.drain()
        for line in sandbox.stdout:
            if not line.startswith("{"):
                continue
            record = json.loads(line)
            with lock:
                if record["ok"]:
                    write_create_only(out_path(record["sample_id"]), record["clock_map"])
                    counts["ok"] += 1
                else:
                    counts["failed"] += 1
                    with (OUT / "failures.jsonl").open("a") as f:
                        f.write(json.dumps(record) + "\n")
                done = counts["ok"] + counts["failed"]
                if not record["ok"] or done % 100 == 0:
                    print("[shard {}] {} done; {}".format(index, done, json.dumps(
                        {k: record.get(k) for k in ("sample_id", "ok", "error", "wall_s")})),
                        flush=True)
        sandbox.wait()
        if sandbox.returncode != 0:
            tail = [l for l in sandbox.stderr.read().splitlines() if l.strip()][-3:]
            print("[shard {}] worker exit {}: {}".format(index, sandbox.returncode, " | ".join(tail)),
                  flush=True)
    finally:
        sandbox.terminate()


@app.local_entrypoint()
def main(limit: int = 0, shards: int = 1, out_name: str = "clockmaps-full"):
    global OUT
    OUT = PRIVATE / out_name
    other = {json.loads(p.read_text()).get("method_version")
             for p in OUT.glob("**/*.clockmap.v*.json")} - {METHOD_VERSION}
    if other:
        raise SystemExit("{} holds maps from {}; this code is {}. Use a new --out-name.".format(
            OUT, sorted(map(str, other)), METHOD_VERSION))
    rows = list(csv.DictReader(base.MANIFEST.open()))
    subdirs = sorted({r["SUBDIRS"] for r in rows})
    remaining = [s for s in subdirs if not out_path(s).exists()]
    todo = remaining[:limit] if limit else remaining
    print("{} welds, {} already mapped, {} to do in {} shard(s)".format(
        len(subdirs), len(subdirs) - len(remaining), len(todo), shards), flush=True)
    if todo:
        keys = ["{}/{}.{}".format(s, s.split("/")[-1], ext) for s in todo
                for ext in ("avi", "flac", "csv")]
        urls = base.sign_all(keys, duration="6h")
        jobs = [{"sample_id": s, "urls": {ext: urls["{}/{}.{}".format(s, s.split("/")[-1], ext)]
                                          for ext in ("avi", "flac", "csv")}} for s in todo]
        OUT.mkdir(parents=True, exist_ok=True)
        lock, counts = threading.Lock(), {"ok": 0, "failed": 0}
        with ThreadPoolExecutor(shards) as pool:
            list(pool.map(lambda a: run_shard(a[0], a[1], lock, counts),
                          enumerate([jobs[i::shards] for i in range(shards)])))
        print("done: {ok} ok, {failed} failed".format(**counts), flush=True)
    maps = [json.loads(p.read_text()) for p in sorted(OUT.glob("**/*.clockmap.v*.json"))]
    (OUT / "summary.json").write_text(json.dumps(summarize(maps), indent=2) + "\n")
    print("summary of {} maps: {}".format(len(maps), OUT / "summary.json"), flush=True)
