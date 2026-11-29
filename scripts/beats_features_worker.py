"""Modal GPU worker for the frozen BEATs embedding run (E04).

Input on stdin (JSON): {"jobs": [{"episode_id", "url", "windows": [[first, end], ...]}]}
with audio sample indices from the window index (null where the window is outside the
capture). Output: one JSON line per weld, {"episode_id", "ok", "sr", "n", "dim",
"valid": [0|1, ...], "file": name of the float16 (n x dim) matrix in the /out volume} in input order, or
{"episode_id", "ok": false, "error"}. The FLAC lives only in a temporary file.

Each window [first, end) is cropped from the 16 kHz recording, zero-padded to 1 s
with a padding mask, run through BEATs.extract_features, and mean-pooled over the
unpadded output tokens. Nothing is fitted.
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
import torch

sys.path.insert(0, "/opt/beats")
from BEATs import BEATs, BEATsConfig  # noqa: E402  (microsoft/unilm, pinned in the image)

CHECKPOINT = "/opt/beats/BEATs_iter3_plus_AS2M.pt"
MAX_BYTES = 20 << 20
WINDOW = 16000      # 1 s at 16 kHz
MIN_SAMPLES = 4000  # windows with under 0.25 s of audio get no vector
BATCH = 128
OUT_DIR = Path("/out")  # an ephemeral Modal Volume the launcher reads after the shard ends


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


def load(job):
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.flac"
            fetch(job["url"], path)
            x, sr = sf.read(path, dtype="float32", always_2d=True)
        return job, x[:, 0], sr, None
    except Exception as error:
        return job, None, None, f"{type(error).__name__}: {error}"[:300]


def main():
    jobs = json.loads(sys.stdin.read())["jobs"]
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = BEATs(BEATsConfig(ckpt["cfg"]))
    model.load_state_dict(ckpt["model"])
    model = model.eval().cuda()
    dim = model.cfg.encoder_embed_dim
    print(json.dumps({"info": "loaded", "dim": dim, "gpu": torch.cuda.get_device_name()}), file=sys.stderr, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        for job, audio, sr, error in pool.map(load, jobs):
            if error is not None:
                print(json.dumps({"episode_id": job["episode_id"], "ok": False, "error": error}), flush=True)
                continue
            try:
                if sr != 16000:
                    raise ValueError(f"sample rate {sr}, expected 16000")
                n = len(job["windows"])
                out = np.zeros((n, dim), dtype=np.float16)
                valid = np.zeros(n, dtype=np.int8)
                todo = []
                for i, (a, b) in enumerate(job["windows"]):
                    if a is None or b is None:
                        continue
                    seg = audio[max(a, 0):min(b, len(audio))]
                    if len(seg) >= MIN_SAMPLES:
                        todo.append((i, seg[:WINDOW]))
                for k in range(0, len(todo), BATCH):
                    part = todo[k:k + BATCH]
                    wav = torch.zeros(len(part), WINDOW)
                    pad = torch.ones(len(part), WINDOW, dtype=torch.bool)
                    for j, (_, seg) in enumerate(part):
                        wav[j, :len(seg)] = torch.from_numpy(seg)
                        pad[j, :len(seg)] = False
                    with torch.no_grad():
                        rep, tok_pad = model.extract_features(wav.cuda(), padding_mask=pad.cuda())
                    rep = rep.float()
                    if tok_pad is None:
                        pooled = rep.mean(1)
                    else:
                        keep = (~tok_pad).unsqueeze(-1).float()
                        pooled = (rep * keep).sum(1) / keep.sum(1).clamp(min=1)
                    pooled = pooled.cpu().numpy()
                    for j, (i, _) in enumerate(part):
                        out[i] = pooled[j]
                        valid[i] = 1
                if not np.isfinite(out.astype(np.float32)).all():
                    raise ValueError("non-finite embedding")
                # The matrix goes to the volume: printing ~160 KB per weld trips
                # Modal's stdout rate limit, which silently drops lines.
                path = OUT_DIR / "{}.f16".format(job["episode_id"])
                path.write_bytes(out.tobytes())
                print(json.dumps({"episode_id": job["episode_id"], "ok": True, "sr": sr, "n": n, "dim": dim,
                                  "valid": valid.tolist(), "file": path.name}), flush=True)
            except Exception as error:
                print(json.dumps({"episode_id": job["episode_id"], "ok": False,
                                  "error": f"{type(error).__name__}: {error}"[:300]}), flush=True)


if __name__ == "__main__":
    main()
