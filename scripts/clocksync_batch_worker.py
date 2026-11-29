"""Modal CPU worker: fetch each weld's AVI, FLAC and CSV by signed URL, build its clock map.

Input on stdin (JSON): {"jobs": [{"sample_id": subdir, "urls": {"avi"|"flac"|"csv": url}}]}.
Output: one JSON line per weld on stdout, {"sample_id", "ok", "clock_map" | "error"}.
Media lives only in a per-weld temporary directory; nothing is uploaded.
"""
import json
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from weldfusion.clocksync import build_clock_map

MAX_BYTES = {"avi": 64 << 20, "flac": 20 << 20, "csv": 4 << 20}


def fetch(url, path, limit):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as src, open(path, "wb") as dst:
                size = 0
                while block := src.read(1 << 20):
                    size += len(block)
                    if size > limit:
                        raise RuntimeError(f"{path.name} exceeds size limit")
                    dst.write(block)
            return
        except RuntimeError:
            raise
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def run(job):
    stem = job["sample_id"].split("/")[-1]
    started = time.time()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / stem
            folder.mkdir()
            for ext, url in job["urls"].items():
                fetch(url, folder / f"{stem}.{ext}", MAX_BYTES[ext])
            clock_map = build_clock_map(folder, episode_id=job["sample_id"])
        return {"sample_id": job["sample_id"], "ok": True, "clock_map": clock_map,
                "wall_s": round(time.time() - started, 2)}
    except Exception as error:  # report per weld; one bad file must not stop the shard
        return {"sample_id": job["sample_id"], "ok": False,
                "error": f"{type(error).__name__}: {error}"[:300]}


def main():
    jobs = json.loads(sys.stdin.read())["jobs"]
    with ThreadPoolExecutor(4) as pool:
        for result in pool.map(run, jobs):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
