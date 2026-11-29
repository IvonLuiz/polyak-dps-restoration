#!/usr/bin/env python3
"""Prepare reusable clean and noisy arrays for the ImageNet benchmark."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from data_preparation.prepare_imagenet_val import DEFAULT_DATASET, IMAGE_NAME, benchmark_ids
from denoising import add_gaussian_noise


SEED = 2026
DEFAULT_SIGMAS = (15, 25, 50)
IMAGE_SHAPE = (256, 256, 3)
PREPROCESSING = "RGB, center square crop, Pillow bilinear resize to 256x256"


def load_clean(path):
    """Apply the DDRM subset transform before adding measurement noise."""
    with Image.open(path) as source:
        rgb = source.convert("RGB")
        width, height = rgb.size
        side = min(width, height)
        left, top = round((width - side) / 2), round((height - side) / 2)
        crop = rgb.crop((left, top, left + side, top + side))
        return np.asarray(crop.resize(IMAGE_SHAPE[:2], Image.Resampling.BILINEAR),
                          dtype=np.float64) / 255


def seeds(name, sigma8):
    """Derive stable, independent observation and sampler seeds."""
    image_id = int(Path(name).stem.rsplit("_", 1)[1])
    noise_key = int(sigma8) if float(sigma8).is_integer() else 1000 + round(sigma8 * 100)
    return [int(value) for value in np.random.SeedSequence(
        [SEED, image_id, noise_key]).generate_state(2)]


def parse_sigma8(value):
    """Parse a positive 8-bit noise level with up to two decimal places."""
    sigma = float(value)
    if not 0 < sigma <= 255 or round(sigma, 2) != sigma:
        raise argparse.ArgumentTypeError("Expected a noise level in (0, 255] with up to two decimals.")
    return int(sigma) if sigma.is_integer() else sigma


def make_observation(clean, name, sigma8):
    """Generate the Gaussian measurement used by the benchmark."""
    noise_seed, _ = seeds(name, sigma8)
    return add_gaussian_noise(clean, sigma8 / 255, np.random.default_rng(noise_seed))


def read_splits(dataset):
    """Verify that the prepared evaluation list matches the published list."""
    manifest = dataset / "splits.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"{manifest} is missing. Run python -m data_preparation.prepare_imagenet_val first.")
    partitions = {key: [] for key in ("prior", "calibration", "evaluation")}
    with manifest.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] not in partitions or not IMAGE_NAME.fullmatch(row["image"]):
                raise ValueError(f"Invalid split entry: {row}")
            partitions[row["split"]].append(row["image"])
    names = [name for ids in partitions.values() for name in ids]
    if not all(partitions.values()) or len(set(names)) != len(names):
        raise ValueError("Expected nonempty, disjoint prior, calibration and evaluation splits.")
    if partitions["evaluation"] != benchmark_ids(dataset):
        raise ValueError("The evaluation split must match the 1,000 filenames in the DDRM list.")
    for name in names:
        if not (dataset / "images" / name).is_file():
            raise FileNotFoundError(f"Missing prepared image: {name}")
    return partitions


def sha256(path):
    """Hash a file without loading it entirely into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_key(name, sigma8=None):
    folder = "clean" if sigma8 is None else f"noisy/sigma_{sigma8}"
    return f"{folder}/{Path(name).stem}.npy"


def write_atomic(path, write, *, exclusive=False):
    """Publish an artifact after its contents have been written."""
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            write(temporary)
            temporary.close()
            if exclusive:
                path.hardlink_to(temporary_path)
            else:
                temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def write_json(path, value, *, exclusive=False):
    write_atomic(path, lambda stream: stream.write((json.dumps(value, indent=2) + "\n").encode()),
                 exclusive=exclusive)


def load_array(source):
    image = np.load(source, allow_pickle=False)
    if image.shape != IMAGE_SHAPE or image.dtype != np.float64:
        raise ValueError(f"Expected a float64 array of shape {IMAGE_SHAPE}.")
    return image


class PreparedObservations:
    """Read and verify the exact arrays shared by the restoration methods."""

    def __init__(self, root, dataset, sigmas):
        self.root = root
        manifest_path = root / "manifest.json"
        try:
            contents = manifest_path.read_bytes()
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"{manifest_path} is missing. Run python -m data_preparation.prepare_imagenet_noisy first."
            ) from error
        manifest = json.loads(contents)
        self.manifest_sha256 = hashlib.sha256(contents).hexdigest()
        if (manifest["version"] != 1 or manifest["seed"] != SEED
                or manifest["splits_sha256"] != sha256(dataset / "splits.csv")
                or manifest["preprocessing"] != PREPROCESSING
                or not set(sigmas).issubset(manifest["sigma_8bit"])):
            raise ValueError(f"{manifest_path} does not match the requested dataset or noise levels.")
        self.hashes = manifest["files"]

    def load(self, name, sigma8=None):
        """Load a clean or noisy array and verify it against the input manifest."""
        key = array_key(name, sigma8)
        path = self.root / key
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != self.hashes.get(key):
            raise ValueError(f"Prepared array differs from its manifest: {path}")
        return load_array(io.BytesIO(contents))


def prepare(dataset, output, sigmas):
    partitions = read_splits(dataset)
    names = partitions["calibration"] + partitions["evaluation"]
    source = dataset / "dataset_source.json"
    recipe = dict(
        version=1, seed=SEED, sigma_8bit=sorted(sigmas),
        splits_sha256=sha256(dataset / "splits.csv"),
        source_sha256=sha256(source) if source.is_file() else None,
        preprocessing=PREPROCESSING, dtype="float64", shape=list(IMAGE_SHAPE),
        noise="additive white Gaussian, without clipping",
        numpy_version=np.__version__, pillow_version=Image.__version__,
        counts={split: len(partitions[split]) for split in ("calibration", "evaluation")},
    )
    output.mkdir(parents=True, exist_ok=True)
    recipe_path = output / "recipe.json"
    try:
        write_json(recipe_path, recipe, exclusive=True)
    except FileExistsError:
        if json.loads(recipe_path.read_text()) != recipe:
            raise ValueError(f"{output} has a different preparation recipe. Use a new --output.") from None

    if (output / "manifest.json").is_file():
        prepared = PreparedObservations(output, dataset, sigmas)
        for name in names:
            for sigma8 in (None, *sigmas):
                prepared.load(name, sigma8)
        print(f"Verified and reused {len(prepared.hashes)} arrays in {output}", flush=True)
        return

    (output / "clean").mkdir(exist_ok=True)
    for sigma8 in sigmas:
        (output / f"noisy/sigma_{sigma8}").mkdir(parents=True, exist_ok=True)

    hashes = {}
    for index, name in enumerate(names, 1):
        clean_key = array_key(name)
        clean_path = output / clean_key
        if clean_path.is_file():
            clean = load_array(clean_path)
        else:
            clean = load_clean(dataset / "images" / name)
            write_atomic(clean_path, lambda stream: np.save(stream, clean, allow_pickle=False))
        hashes[clean_key] = sha256(clean_path)

        for sigma8 in sigmas:
            key = array_key(name, sigma8)
            path = output / key
            if path.is_file():
                load_array(path)
            else:
                observed = make_observation(clean, name, sigma8)
                write_atomic(path, lambda stream: np.save(stream, observed, allow_pickle=False))
            hashes[key] = sha256(path)
        if index % 100 == 0 or index == len(names):
            print(f"Prepared {index}/{len(names)} images", flush=True)

    write_json(output / "manifest.json", {**recipe, "files": hashes})
    print(f"Prepared {len(hashes)} arrays in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, help="Defaults to observations/ within the dataset.")
    parser.add_argument("--sigmas", type=parse_sigma8, nargs="+", default=DEFAULT_SIGMAS)
    args = parser.parse_args()
    if len(set(args.sigmas)) != len(args.sigmas):
        parser.error("--sigmas must contain distinct values")
    prepare(args.dataset, args.output or args.dataset / "observations", args.sigmas)


if __name__ == "__main__":
    main()
