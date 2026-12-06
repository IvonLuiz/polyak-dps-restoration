"""Run the ImageNet denoising benchmark: Wiener, DDRM and DPS on the same observations.

Each finished (image, noise level, method family) is stored in results.sqlite, so an
interrupted run resumes where it stopped. manifest.json records the configuration and the
SHA-256 of every implementation file; a folder only resumes with the same configuration
and code. Change either and use a new --output.
"""

import argparse
import fcntl
import importlib.metadata
import json
import platform
import sqlite3
import time
from pathlib import Path

import numpy as np

from data_preparation.prepare_imagenet_noisy import (
    PREPROCESSING, SEED, PreparedObservations, parse_sigma8, read_splits, seeds, sha256,
    write_atomic, write_json,
)
from data_preparation.prepare_imagenet_val import ARCHIVE_MD5, DEFAULT_DATASET, ROOT
from evaluation.imagenet_ddrm import DDRM_ETA, DDRM_ETA_B, DDRM_STEPS, DDRMRunner
from evaluation.imagenet_dps import (
    ARMIJO_CONTRACTION, ARMIJO_MAX_TRIALS, ARMIJO_SUFFICIENT_DECREASE, DPS_SCALE, DPSRunner,
)
from evaluation.imagenet_evaluation import PROJECTED_METHODS, PROJECTION_C, calibrate_wiener, evaluate
from evaluation.imagenet_reports import export_gallery, export_results, restoration_path
from evaluation.imagenet_wiener import WINDOW_CANDIDATES, WienerRunner, streaming_prior


FAMILIES = ("ddrm", "wiener", "dps")
DEFAULT_SIGMA8 = 25
DEFAULT_DPS_STEPS = 1000
IMPLEMENTATION_FILES = (
    "scripts/run_imagenet_benchmark.py", "data_preparation/prepare_imagenet_noisy.py",
    "denoising.py", "optimization_consistency.py", "optimization_line_search.py",
    "ddrm_baseline.py", "dps_baseline.py",
    "evaluation/imagenet_benchmark.py", "evaluation/imagenet_evaluation.py",
    "evaluation/imagenet_reports.py", "evaluation/imagenet_measurement.py",
    "evaluation/imagenet_wiener.py", "evaluation/imagenet_dps.py", "evaluation/imagenet_ddrm.py",
)
SETTINGS = {
    "window_candidates": list(WINDOW_CANDIDATES),
    "dps_scale": DPS_SCALE,
    "ddrm_steps": DDRM_STEPS,
    "ddrm_eta": DDRM_ETA,
    "ddrm_eta_b": DDRM_ETA_B,
    "projection_c": PROJECTION_C,
    "projection_methods": list(PROJECTED_METHODS),
    "armijo_contraction": ARMIJO_CONTRACTION,
    "armijo_sufficient_decrease": ARMIJO_SUFFICIENT_DECREASE,
    "armijo_max_trials": ARMIJO_MAX_TRIALS,
}


def check_manifest(path, configuration):
    """Write the manifest on the first run; afterwards, refuse a different configuration."""
    if not path.exists():
        write_json(path, configuration)
        return
    stored = json.loads(path.read_text())
    if stored == configuration:
        return
    changed = sorted(key for key in stored.keys() | configuration.keys()
                     if stored.get(key) != configuration.get(key))
    files = stored.get("implementation_sha256", {})
    code = sorted(name for name, digest in configuration.get("implementation_sha256", {}).items()
                  if files.get(name) != digest)
    detail = f" (changed files: {', '.join(code)})" if code else ""
    raise ValueError(f"{path} was written with a different configuration: "
                     f"{', '.join(changed)}{detail}. Use a new --output.")


def benchmark_configuration(args, prepared, calibration_names, evaluation_names):
    source_file = args.dataset / "dataset_source.json"
    source = (json.loads(source_file.read_text()) if source_file.is_file()
              else {"format": "official_tar", "validation_archive_md5": ARCHIVE_MD5})
    return dict(
        dataset="ImageNet ILSVRC2012 validation (DDRM/DGP 1,000-image split)",
        dataset_source=source,
        splits_sha256=sha256(args.dataset / "splits.csv"),
        seed=SEED, sigma_8bit=list(args.sigmas), dps_steps=args.dps_steps,
        calibration_images=len(calibration_names), evaluation_images=len(evaluation_names),
        preprocessing=PREPROCESSING,
        observations_manifest_sha256=prepared.manifest_sha256,
        metrics="MSE, PSNR and SSIM without final clipping; data_range=1",
        timing="Warmup excluded; synchronized GPU timing; projection measured on CPU",
        implementation_sha256={name: sha256(ROOT / name) for name in IMPLEMENTATION_FILES},
        platform=platform.platform(), python=platform.python_version(),
        versions={name: importlib.metadata.version(name)
                  for name in ("numpy", "scipy", "scikit-image", "Pillow")},
        **SETTINGS,
    )


def run(args):
    """Hold an exclusive lock so two processes never write the same benchmark folder."""
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another benchmark is writing to {args.output}.") from error
        run_locked(args)


def run_locked(args):
    splits = read_splits(args.dataset)
    prepared = PreparedObservations(args.observations, args.dataset, args.sigmas)
    calibration_names = splits["calibration"][:args.calibration_limit]
    evaluation_names = splits["evaluation"][:args.limit]
    families = [family for family in FAMILIES if family in args.methods]
    output = args.output

    check_manifest(output / "manifest.json",
                   benchmark_configuration(args, prepared, calibration_names, evaluation_names))
    (output / "splits.csv").write_bytes((args.dataset / "splits.csv").read_bytes())

    model = None

    def make_runner(family):
        nonlocal model
        if family == "wiener":
            return WienerRunner(streaming_prior(args.dataset / "images", splits["prior"]))
        import torch
        from ddrm_baseline import load_pretrained_model
        if model is None:
            model = load_pretrained_model(device="cuda", use_fp16=False)
        if family == "ddrm":
            return DDRMRunner(model, torch)
        return DPSRunner(model, torch, args.dps_steps)

    if any(family != "wiener" for family in families):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Run --methods wiener to evaluate on CPU.")
        from ddrm_baseline import CHECKPOINT
        check_manifest(output / "diffusion_environment.json", dict(
            precision="FP32", checkpoint_sha256=sha256(CHECKPOINT),
            gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
            versions={name: importlib.metadata.version(name) for name in ("torch", "torchvision")},
        ))

    connection = sqlite3.connect(output / "results.sqlite")
    for table in ("calibration", "cases"):
        connection.execute(f"CREATE TABLE IF NOT EXISTS {table} "
                           "(image TEXT, sigma REAL, family TEXT, payload TEXT, "
                           "PRIMARY KEY (image, sigma, family))")
    try:
        for family in families:
            done = set(connection.execute("SELECT image, sigma FROM cases WHERE family = ?", (family,)))
            pending = [(name, sigma8) for name in evaluation_names for sigma8 in args.sigmas
                       if (name, sigma8) not in done]
            print(f"{family}: {len(pending)} pending image/noise pairs", flush=True)
            if pending:
                run_family(family, make_runner(family), pending, connection, prepared,
                           calibration_names, args.sigmas, output)
    finally:
        try:
            export_results(connection, output, len(evaluation_names))
            export_gallery(connection, output, evaluation_names[:args.gallery_count],
                           args.sigmas, prepared)
        finally:
            connection.close()
    print(f"Reports: {output}")


def run_family(family, runner, pending, connection, prepared, calibration_names, sigmas, output):
    """Calibrate (Wiener only), warm up, then restore and score every pending pair."""
    parameters = dict.fromkeys(sigmas)
    if family == "wiener":
        selected = {sigma8: calibrate_wiener(connection, prepared, calibration_names, sigma8, runner)
                    for sigma8 in sigmas}
        write_json(output / f"calibration_{family}.json", selected)
        parameters = {sigma8: options["window"] for sigma8, options in selected.items()}

    warm_name, warm_sigma8 = calibration_names[0], sigmas[0]
    _, sampler_seed = seeds(warm_name, warm_sigma8)
    runner.warmup(prepared.load(warm_name, warm_sigma8), warm_sigma8 / 255, sampler_seed,
                  parameters[warm_sigma8])

    started = time.perf_counter()
    for index, (name, sigma8) in enumerate(pending, 1):
        try:
            clean, observed = prepared.load(name), prepared.load(name, sigma8)
            rows, estimates = evaluate(name, sigma8, clean, observed, runner, parameters[sigma8])
            for method, estimate in estimates.items():
                if method == "noisy":
                    continue
                path = restoration_path(output, method, name, sigma8)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_atomic(path, lambda stream: np.save(stream, estimate, allow_pickle=False))
            with connection:
                connection.execute("INSERT INTO cases VALUES (?, ?, ?, ?)",
                                   (name, sigma8, family, json.dumps(rows, allow_nan=False)))
        except Exception as error:
            raise RuntimeError(f"{family} failed for {name} at sigma {sigma8}/255.") from error
        if index == 1 or index % 10 == 0 or index == len(pending):
            elapsed = (time.perf_counter() - started) / index
            print(f"{family}: {index}/{len(pending)} new pairs, {elapsed:.1f} s/pair", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--observations", type=Path,
                        help="Prepared clean and noisy arrays. Default: <dataset>/observations.")
    parser.add_argument("--output", type=Path, help="Default: outputs/imagenet_sigma_<levels>.")
    parser.add_argument("--methods", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--limit", type=int, help="Evaluate only the first N images in list order.")
    parser.add_argument("--calibration-limit", type=int,
                        help="Choose the Wiener window on the first N calibration images only.")
    parser.add_argument("--sigmas", type=parse_sigma8, nargs="+", default=[DEFAULT_SIGMA8],
                        help="Noise levels in 8-bit units.")
    parser.add_argument("--dps-steps", type=int, default=DEFAULT_DPS_STEPS)
    parser.add_argument("--gallery-count", type=int, default=6)
    args = parser.parse_args()
    if not 2 <= args.dps_steps <= 1000:
        parser.error("--dps-steps must be between 2 and 1000")
    if any(n is not None and n < 1 for n in (args.limit, args.calibration_limit)):
        parser.error("--limit and --calibration-limit must be positive")
    if args.gallery_count < 0:
        parser.error("--gallery-count must be nonnegative")
    if len(set(args.sigmas)) != len(args.sigmas):
        parser.error("--sigmas must contain distinct values")
    args.observations = args.observations or args.dataset / "observations"
    args.output = args.output or ROOT / "outputs" / ("imagenet_sigma_" + "_".join(map(str, args.sigmas)))
    run(args)
