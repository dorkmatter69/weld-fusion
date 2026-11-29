"""Modal CPU worker for the ``audio-stats-v1`` feature set.

Input on stdin (JSON): {"jobs": [{"episode_id", "url", "windows": [[first, end, is_arc], ...]}]}
with sample indices from the window index. Output: one JSON line per weld,
{"episode_id", "ok", "sr", "weld": [...], "windows": [[...], ...]} in input order, or
{"episode_id", "ok": false, "error"}. The FLAC lives only in a temporary file.
"""
import json
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from weldfusion import audio_features as af

MAX_BYTES = 20 << 20


def fetch(url, path):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as src, open(path, "wb") as dst:
                size = 0
                while block := src.read(1 << 20):
                    size += len(block)
                    if size > MAX_BYTES:
                        raise RuntimeError("FLAC exceeds size limit")
                    dst.write(block)
            return
        except RuntimeError:
            raise
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def clean(v):
    return [None if not np.isfinite(x) else float(f"{x:.6g}") for x in v]


def run(job):
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.flac"
            fetch(job["url"], path)
            x, sr = sf.read(path, dtype="float32", always_2d=True)
        frames, centres = af.frame_features(x[:, 0], sr)
        wins = [clean(af.window_features(frames, centres, a, b)) for a, b, _ in job["windows"]]
        arc = [(a, b) for a, b, is_arc in job["windows"] if is_arc]
        weld = clean(af.weld_features(frames, centres, arc, sr))
        return {"episode_id": job["episode_id"], "ok": True, "sr": sr, "weld": weld, "windows": wins}
    except Exception as error:
        return {"episode_id": job["episode_id"], "ok": False, "error": f"{type(error).__name__}: {error}"[:300]}


def main():
    jobs = json.loads(sys.stdin.read())["jobs"]
    with ThreadPoolExecutor(4) as pool:
        for result in pool.map(run, jobs):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
