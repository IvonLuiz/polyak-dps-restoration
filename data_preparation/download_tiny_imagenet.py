#!/usr/bin/env python3
"""Download and extract Tiny ImageNet from Stanford CS231n using the standard library."""

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


URL = "https://cs231n.stanford.edu/tiny-imagenet-200.zip"
ROOT = Path(__file__).resolve().parents[1]
EXPECTED_IMAGES = {"train": 100_000, "val": 10_000, "test": 10_000}


def image_counts(folder):
    return {split: sum(1 for _ in (folder / split).rglob("*.JPEG"))
            for split in EXPECTED_IMAGES}


def download(archive):
    """Resume a .part file if the server supports Range; never use a partial ZIP archive."""
    partial = archive.with_suffix(".zip.part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "image-denoiser-academic/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(URL, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise RuntimeError("Resposta Range incompatível com o arquivo parcial.")
        else:
            offset = 0
        total = int(response.headers.get("Content-Length", 0)) + offset
        done = offset
        last_report = 0.0
        with partial.open("ab" if offset else "wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                done += len(chunk)
                if time.monotonic() - last_report >= 5:
                    print(f"Download: {done / 1e6:.1f} / {total / 1e6:.1f} MB", flush=True)
                    last_report = time.monotonic()
        if total and done != total:
            raise RuntimeError("Download incompleto. Execute novamente para retomar.")
    partial.replace(archive)


def prepare(destination):
    destination.mkdir(parents=True, exist_ok=True)
    dataset = destination / "tiny-imagenet-200"
    marker = dataset / ".download_manifest.json"
    if marker.exists() and image_counts(dataset) == EXPECTED_IMAGES:
        print(f"Dataset já disponível: {dataset}")
        return

    archive = destination / "tiny-imagenet-200.zip"
    if not archive.exists():
        # Allow space for the ZIP archive, extraction, and filesystem overhead for small files.
        if shutil.disk_usage(destination).free < 2 * 1024**3:
            raise RuntimeError("Reserve pelo menos 2 GiB livres para baixar e extrair.")
        download(archive)

    print("Verificando o ZIP e extraindo as imagens...", flush=True)
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    with zipfile.ZipFile(archive) as zipped:
        for item in zipped.infolist():
            parts = PurePosixPath(item.filename).parts
            if (not parts or parts[0] != "tiny-imagenet-200"
                    or ".." in parts or "\\" in item.filename):
                raise RuntimeError(f"Caminho inesperado no ZIP: {item.filename}")
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise RuntimeError("Links simbólicos não são aceitos no ZIP.")
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise RuntimeError("O destino da extração está fora da pasta de dados.")
        required = sum(item.file_size for item in zipped.infolist()) + 512 * 1024**2
        if shutil.disk_usage(destination).free < required:
            raise RuntimeError("Espaço insuficiente para extrair o ZIP.")
        # ZipFile verifies the CRC when reading each file during extraction.
        zipped.extractall(destination)

    counts = image_counts(dataset)
    if counts != EXPECTED_IMAGES:
        raise RuntimeError(f"Contagem inesperada: {counts}; esperado: {EXPECTED_IMAGES}")
    if len((dataset / "wnids.txt").read_text().splitlines()) != 200:
        raise RuntimeError("Esperadas 200 classes em wnids.txt.")
    manifest = {
        "dataset": "Tiny ImageNet-200 (não é o ImageNet-1k completo)",
        "source": URL,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_bytes": archive.stat().st_size,
        "sha256": digest.hexdigest(),
        "integrity": "CRC do ZIP e contagem; SHA-256 local para rastreabilidade",
        "images": counts,
        "resolution": [64, 64],
        "classes": 200,
    }
    marker.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Pronto: {dataset}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    try:
        prepare(args.data_dir.resolve())
    except (OSError, ValueError, RuntimeError, urllib.error.URLError, zipfile.BadZipFile) as exc:
        print(f"Falha: {exc}\nExecute novamente para retomar o download, se parcial.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
