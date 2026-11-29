#!/usr/bin/env python3
"""Fetch the pinned official DDRM source and optionally its ImageNet checkpoint."""

import argparse
import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT / "third_party" / "ddrm"
COMMIT = "32b6b3ccfda532ba01c9cc5b6e7456c3a06a6ca2"
MODEL_URL = "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt"
CHECKPOINT = ROOT / "checkpoints" / "ddrm" / "256x256_diffusion_uncond.pt"


def prepare_source():
    if not REPOSITORY.exists():
        REPOSITORY.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "https://github.com/bahjat-kawar/ddrm.git",
                        str(REPOSITORY)], check=True)
        subprocess.run(["git", "-C", str(REPOSITORY), "checkout", COMMIT], check=True)
    revision = subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True).strip()
    if revision != COMMIT:
        raise RuntimeError(f"Expected DDRM revision {COMMIT}; found {revision}.")
    # The only upstream patch replaces a hard-coded CUDA transfer with input.device.
    # This lets numerical smoke tests use CPU without changing the sampler equations.
    source = REPOSITORY / "functions" / "denoising.py"
    text = source.read_text()
    before, after = "xt = xs[-1].to('cuda')", "xt = xs[-1].to(x.device)"
    if before in text:
        source.write_text(text.replace(before, after))
    elif after not in text:
        raise RuntimeError("Unexpected upstream sampler; the device patch could not be verified.")
    print(f"DDRM source ready: {revision}")


def download_checkpoint():
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if not CHECKPOINT.exists():
        partial = CHECKPOINT.with_suffix(".pt.part")
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        request = urllib.request.Request(MODEL_URL, headers=headers)
        with urllib.request.urlopen(request, timeout=90) as response:
            if response.status != 206:
                offset = 0
            elif not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise RuntimeError("Unexpected download range.")
            total = int(response.headers.get("Content-Length", 0)) + offset
            downloaded = offset
            report_at = offset
            with partial.open("ab" if offset else "wb") as target:
                while block := response.read(8 * 1024**2):
                    target.write(block)
                    downloaded += len(block)
                    if downloaded - report_at >= 128 * 1024**2:
                        print(f"Checkpoint: {downloaded / 1e9:.2f}/{total / 1e9:.2f} GB", flush=True)
                        report_at = downloaded
            if total and downloaded != total:
                raise RuntimeError("Incomplete checkpoint; rerun to resume.")
        partial.replace(CHECKPOINT)
    digest = hashlib.sha256()
    with CHECKPOINT.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    manifest = {
        "source": MODEL_URL, "ddrm_commit": COMMIT,
        "checkpoint_bytes": CHECKPOINT.stat().st_size,
        "sha256_local": digest.hexdigest(),
        "hash_note": "Local provenance hash, not an upstream signature.",
        "model": "ImageNet unconditional RGB 256x256, guided-diffusion",
        "upstream_patch": "xs[-1].to('cuda') -> xs[-1].to(x.device)",
    }
    CHECKPOINT.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Checkpoint ready: {CHECKPOINT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-model", action="store_true",
                        help="Download the official pretrained checkpoint (several GB).")
    args = parser.parse_args()
    prepare_source()
    if args.download_model:
        download_checkpoint()
