#!/usr/bin/env python3
"""Prepare the DDRM benchmark from the official TAR or Hugging Face validation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import tarfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data" / "imagenet_2012"
ARCHIVE_NAME = "ILSVRC2012_img_val.tar"
ARCHIVE_MD5 = "29b22e2961454d5413ddabcf34fc5622"
LIST_URL = ("https://raw.githubusercontent.com/XingangPan/deep-generative-prior/"
            "master/scripts/imagenet_val_1k.txt")
LIST_SHA256 = "ea8bdfc30918c69a44a408918e739ab10d132a74054677b59096208baf4732cb"
IMAGE_NAME = re.compile(r"ILSVRC2012_val_\d{8}\.JPEG")
HF_IMAGE_NAME = re.compile(r"(ILSVRC2012_val_\d{8})(?:_n\d{8})?\.JPEG", re.IGNORECASE)
HF_REPO = "ILSVRC/imagenet-1k"
HF_REVISION = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
HF_SHARDS = 14
SPLIT_SEED = 2026


def benchmark_ids(dataset):
    """Read or retrieve the verified list in the authors' order."""
    path = dataset / "imagenet_val_1k.txt"
    if path.is_file():
        data = path.read_bytes()
    else:
        with urlopen(LIST_URL, timeout=30) as response:
            data = response.read(64 * 1024)
    if hashlib.sha256(data).hexdigest() != LIST_SHA256:
        raise ValueError("The file list differs from the verified DDRM/DGP list.")
    rows = [line.split() for line in data.decode("ascii").splitlines()]
    ids = [row[0] for row in rows]
    if len(ids) != 1000 or len(set(ids)) != 1000 or not all(map(IMAGE_NAME.fullmatch, ids)):
        raise ValueError("Expected 1,000 distinct ImageNet validation filenames.")
    if not path.exists():
        path.write_bytes(data)
    return ids


def archive_md5(archive):
    """Stream the archive into the checksum published by ImageNet."""
    digest = hashlib.md5(usedforsecurity=False)
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_partitions(dataset, prior_count, calibration_count):
    """Use the original DDRM IDs and select two disjoint supporting splits."""
    if prior_count < 1 or calibration_count < 1 or prior_count + calibration_count > 49000:
        raise ValueError("Expected positive prior and calibration sizes totaling at most 49,000.")
    dataset.mkdir(parents=True, exist_ok=True)
    evaluation = benchmark_ids(dataset)
    evaluation_set = set(evaluation)
    other = [name for i in range(1, 50001)
             if (name := f"ILSVRC2012_val_{i:08}.JPEG") not in evaluation_set]
    random.Random(SPLIT_SEED).shuffle(other)
    return {
        "prior": other[:prior_count],
        "calibration": other[prior_count:prior_count + calibration_count],
        "evaluation": evaluation,
    }


def check_source(dataset, source, *, record=False):
    """Prevent a partial or complete extraction from mixing different sources."""
    path = dataset / "dataset_source.json"
    if path.exists():
        if json.loads(path.read_text()) != source:
            raise ValueError(f"{dataset} already uses another source. Pass a different --dataset.")
    elif source["format"] == "huggingface_parquet" and (dataset / "splits.csv").exists():
        raise ValueError(f"{dataset} already contains a prepared TAR dataset. Pass a different --dataset.")
    elif record:
        temporary = path.with_suffix(".part")
        temporary.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


def publish_splits(dataset, partitions):
    """Mark the dataset ready after all selected files have been written."""
    temporary = dataset / "splits.csv.part"
    with temporary.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["split", "image"])
        for partition, ids in partitions.items():
            writer.writerows((partition, name) for name in ids)
    temporary.replace(dataset / "splits.csv")
    print(f"Prepared {sum(map(len, partitions.values()))} images in {dataset}")


def prepare(dataset, archive, *, prior_count=1000, calibration_count=200):
    """Extract only selected images from the TAR verified against the official MD5."""
    if not archive.is_file():
        raise FileNotFoundError(
            f"{archive} is missing. Pass --source huggingface or put the official "
            "validation TAR at that path (or pass --archive).")
    partitions = split_partitions(dataset, prior_count, calibration_count)
    source = {"format": "official_tar", "validation_archive_md5": ARCHIVE_MD5}
    check_source(dataset, source)
    print(f"Verifying {archive}...", flush=True)
    if archive_md5(archive) != ARCHIVE_MD5:
        raise ValueError("Validation TAR does not match the official ImageNet MD5.")

    selected = {name for ids in partitions.values() for name in ids}
    images = dataset / "images"
    images.mkdir(exist_ok=True)
    extracted = set()
    with tarfile.open(archive, "r|") as bundle:
        for member in bundle:
            name = member.name.removeprefix("./")
            if name not in selected:
                continue
            if not member.isfile() or name in extracted:
                raise ValueError(f"Invalid archive member: {name}")
            target = images / name
            temporary = target.with_suffix(".part")
            with bundle.extractfile(member) as stream, temporary.open("wb") as out:
                shutil.copyfileobj(stream, out)
            temporary.replace(target)
            extracted.add(name)
    if extracted != selected:
        raise ValueError(f"Validation TAR is missing {len(selected - extracted)} selected images.")

    check_source(dataset, source, record=True)
    publish_splits(dataset, partitions)


def prepare_huggingface(dataset, *, local_files_only=False,
                        prior_count=1000, calibration_count=200):
    """Read validation shards synchronously and save only the selected image bytes."""
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import ParquetFile

    partitions = split_partitions(dataset, prior_count, calibration_count)
    source = {
        "format": "huggingface_parquet",
        "repository": HF_REPO,
        "revision": HF_REVISION,
        "split": "validation",
        "validation_archive_md5": None,
    }
    check_source(dataset, source, record=True)
    selected = {name for ids in partitions.values() for name in ids}
    expected = {f"ILSVRC2012_val_{i:08}.JPEG" for i in range(1, 50001)}
    images = dataset / "images"
    images.mkdir(exist_ok=True)
    seen = set()
    extracted = set()
    for index in range(HF_SHARDS):
        shard = f"data/validation-{index:05d}-of-{HF_SHARDS:05d}.parquet"
        path = hf_hub_download(HF_REPO, shard, repo_type="dataset",
                               revision=HF_REVISION, token=None if local_files_only else True,
                               cache_dir=dataset / ".hf-cache",
                               local_files_only=local_files_only)
        # Read local files without background prefetch or a streaming dataset iterator.
        with ParquetFile(path, pre_buffer=False) as parquet:
            for batch in parquet.iter_batches(columns=["image"], batch_size=128, use_threads=False):
                for row in batch.column(0).to_pylist():
                    filename = Path(row["path"] or "").name
                    match = HF_IMAGE_NAME.fullmatch(filename)
                    name = f"{match[1]}.JPEG" if match else None
                    if name not in expected or name in seen:
                        raise ValueError(f"Invalid or duplicate validation filename: {filename}")
                    seen.add(name)
                    if name in selected:
                        if not row["bytes"]:
                            raise ValueError(f"Missing image bytes: {filename}")
                        target = images / name
                        temporary = target.with_suffix(".part")
                        temporary.write_bytes(row["bytes"])
                        temporary.replace(target)
                        extracted.add(name)
        print(f"Validation shard {index + 1}/{HF_SHARDS}: "
              f"{len(extracted)}/{len(selected)} selected images", flush=True)
    if seen != expected or extracted != selected:
        raise ValueError("Hugging Face validation files do not cover the expected ImageNet IDs.")
    publish_splits(dataset, partitions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--source", choices=["tar", "huggingface"], default="tar")
    parser.add_argument("--local-files-only", action="store_true",
                        help="Read the Hugging Face shards already cached under the dataset directory.")
    args = parser.parse_args(argv)
    if args.source == "huggingface":
        if args.archive:
            parser.error("--archive is only valid for the TAR source")
        prepare_huggingface(args.dataset, local_files_only=args.local_files_only)
    else:
        if args.local_files_only:
            parser.error("--local-files-only requires --source huggingface")
        prepare(args.dataset, args.archive or args.dataset / ARCHIVE_NAME)


if __name__ == "__main__":
    main()
