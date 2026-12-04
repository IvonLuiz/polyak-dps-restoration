"""Configure and coordinate ImageNet benchmark runs."""

import argparse
from contextlib import closing
import fcntl
import importlib.metadata
import json
from pathlib import Path
import platform
import sqlite3
import time

import numpy as np

from data_preparation.prepare_imagenet_noisy import (
    DEFAULT_SIGMAS, PREPROCESSING, SEED, PreparedObservations, parse_sigma8,
    read_splits, seeds, sha256, write_atomic, write_json,
)
from data_preparation.prepare_imagenet_val import ARCHIVE_MD5, DEFAULT_DATASET, ROOT
from evaluation.benchmark_provenance import calibrated_dps_implementation_hashes
from evaluation.imagenet_ddrm import DDRMRunner, DDRM_ETA, DDRM_ETA_B, DDRM_STEPS
from evaluation.imagenet_dps import (
    DPSRunner, DPS_SCALE, ARMIJO_CONTRACTION, ARMIJO_SUFFICIENT_DECREASE,
    ARMIJO_MAX_TRIALS,
)
from evaluation.imagenet_evaluation import PROJECTION_C, calibrate_wiener, evaluate, load_case
from evaluation.imagenet_reports import export_gallery, export_results, restoration_path
from evaluation.imagenet_wiener import WienerRunner, WINDOW_CANDIDATES, streaming_prior


FAMILIES = ("ddrm", "wiener", "dps")
PREVIOUS_BENCHMARK_HASHES = (
    "8617d7d35f9ccae1efec2563bc23b4dace62087ca3458dd299d6778219a45718",
    "f39547431fbd4f0142ae3be49bcc173934e95d399fb2b3ace4fd130cedb44284",
    "fd8696990ade2dca3ba7cb58a8a5eeebed0fdfeb022dba220f51bab2146a43d1",
    "b74f9321132c0102259eb47d1ade41417f14ee21dd90d881ba92e2ee7d88688f",
)
PREVIOUS_DPS_HASH = "dc93a097ca3c4e3c1c16254ad9c2af097fafddfa199402b40f862e1800a7d4f3"
PREVIOUS_EVALUATION_HASH = "cf2b439349fe36a379c55dd02652571c3dfbf2bfc46127f04bc70155168336f4"
DPS_STEPS_BY_PROTOCOL = {"main": 1000, "accelerated": 100, "reference": 100}
MAIN_SIGMA8 = 25
MAIN_PROJECTION_METHODS = ("dps",)
REFERENCE_SIGMA8 = 12.75
REFERENCE_LIMIT = 20
IMPLEMENTATION_FILES = (
    "scripts/run_imagenet_benchmark.py", "data_preparation/prepare_imagenet_noisy.py",
    "denoising.py", "optimization_consistency.py", "ddrm_baseline.py",
    "dps_baseline.py", "optimization_line_search.py",
    "evaluation/benchmark_provenance.py", "evaluation/imagenet_benchmark.py",
    "evaluation/imagenet_evaluation.py", "evaluation/imagenet_reports.py",
    "evaluation/imagenet_measurement.py", "evaluation/imagenet_wiener.py",
    "evaluation/imagenet_dps.py", "evaluation/imagenet_ddrm.py",
)
SETTINGS = {
    "window_candidates": list(WINDOW_CANDIDATES),
    "dps_scale": DPS_SCALE,
    "ddrm_steps": DDRM_STEPS,
    "ddrm_eta": DDRM_ETA,
    "ddrm_eta_b": DDRM_ETA_B,
    "projection_c": PROJECTION_C,
    "armijo_contraction": ARMIJO_CONTRACTION,
    "armijo_sufficient_decrease": ARMIJO_SUFFICIENT_DECREASE,
    "armijo_max_trials": ARMIJO_MAX_TRIALS,
}


def run(args):
    """Prevent concurrent writers from updating the same benchmark directory."""
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another benchmark is writing to {args.output}.") from error
        run_locked(args)


def run_locked(args):
    partitions = read_splits(args.dataset)
    images = args.dataset / "images"
    prepared = (PreparedObservations(args.observations, args.dataset, args.sigmas)
                if args.observations else None)
    output = args.output
    calibration_names = partitions["calibration"][:args.calibration_limit]
    evaluation_names = partitions["evaluation"][:args.limit]
    projection_methods = MAIN_PROJECTION_METHODS if args.protocol == "main" else None
    families = [family for family in FAMILIES if family in args.methods]
    if args.protocol == "reference" and "dps" in families:
        families.append("dps_1000")
    diffusion = any(family != "wiener" for family in families)
    torch = None
    model = None
    source_file = args.dataset / "dataset_source.json"
    source = (json.loads(source_file.read_text()) if source_file.is_file()
              else {"format": "official_tar", "validation_archive_md5": ARCHIVE_MD5})
    configuration = dict(
        protocol=args.protocol,
        dataset="ImageNet ILSVRC2012 validation (DDRM/DGP 1,000-image split)",
        dataset_source=source,
        splits_sha256=sha256(args.dataset / "splits.csv"),
        seed=SEED, sigma_8bit=list(args.sigmas), dps_steps=args.dps_steps,
        reference_dps_steps=1000 if args.protocol == "reference" else None,
        calibration_images=len(calibration_names), evaluation_images=len(evaluation_names),
        preprocessing=PREPROCESSING,
        observations_manifest_sha256=prepared.manifest_sha256 if prepared else None,
        metrics="MSE, PSNR and SSIM without final clipping; data_range=1",
        timing="Warmup excluded; synchronized GPU timing; projection measured on CPU",
        implementation_sha256={name: sha256(ROOT / name) for name in IMPLEMENTATION_FILES},
        platform=platform.platform(), python=platform.python_version(),
        versions={name: importlib.metadata.version(name)
                  for name in ("numpy", "scipy", "scikit-image", "Pillow")},
        **SETTINGS,
    )
    if projection_methods is not None:
        configuration["projection_methods"] = list(projection_methods)
    check_benchmark_manifest(output / "manifest.json", configuration)
    (output / "splits.csv").write_bytes((args.dataset / "splits.csv").read_bytes())

    if diffusion:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Run --methods wiener to evaluate on CPU.")
        from ddrm_baseline import CHECKPOINT, load_pretrained_model

        check_manifest(output / "diffusion_environment.json", dict(
            precision="FP32", checkpoint_sha256=sha256(CHECKPOINT),
            gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
            versions={name: importlib.metadata.version(name) for name in ("torch", "torchvision")},
        ))

    connection = sqlite3.connect(output / "results.sqlite")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS calibration "
        "(image TEXT, sigma REAL, family TEXT, payload TEXT, PRIMARY KEY (image, sigma, family))")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS cases "
        "(image TEXT, sigma REAL, family TEXT, payload TEXT, PRIMARY KEY (image, sigma, family))")
    try:
        for family in families:
            done = set(connection.execute("SELECT image, sigma FROM cases WHERE family = ?", (family,)))
            pending = [(name, sigma8) for name in evaluation_names for sigma8 in args.sigmas
                       if (name, sigma8) not in done]
            print(f"{family}: {len(pending)} pending image/noise pairs", flush=True)
            if not pending:
                continue
            if family == "wiener":
                runner = WienerRunner(streaming_prior(images, partitions["prior"]))
            else:
                if model is None:
                    model = load_pretrained_model(device="cuda", use_fp16=False)
                if family == "ddrm":
                    runner = DDRMRunner(model, torch)
                else:
                    reference = family == "dps_1000"
                    steps = 1000 if reference else args.dps_steps
                    runner = DPSRunner(model, torch, steps, reference=reference)

            parameters = dict.fromkeys(args.sigmas)
            if family == "wiener":
                selected = {
                    sigma8: calibrate_wiener(connection, images, calibration_names, sigma8,
                                             runner, prepared=prepared)
                    for sigma8 in args.sigmas
                }
                write_json(output / f"calibration_{family}.json", selected)
                parameters = {sigma8: options["window"] for sigma8, options in selected.items()}

            warm_name = calibration_names[0]
            sigma8 = args.sigmas[0]
            _, observed = load_case(images, prepared, warm_name, sigma8)
            _, sampler_seed = seeds(warm_name, sigma8)
            runner.warmup(observed, sigma8 / 255, sampler_seed, parameters[sigma8])

            started = time.perf_counter()
            for index, (name, sigma8) in enumerate(pending, 1):
                try:
                    clean, observed = load_case(images, prepared, name, sigma8)
                    rows, estimates = evaluate(
                        name, sigma8, clean, observed, runner, parameters[sigma8],
                        projection_methods=projection_methods)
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
                    print(f"{family}: {index}/{len(pending)} new pairs, {elapsed:.1f} s/pair",
                          flush=True)
    finally:
        try:
            export_results(connection, output, len(evaluation_names))
            export_gallery(connection, output, evaluation_names[:args.gallery_count],
                           args.sigmas, images, prepared)
        finally:
            connection.close()
    print(f"Reports: {output}")


def check_manifest(path, configuration):
    if path.exists():
        if json.loads(path.read_text()) != configuration:
            raise ValueError(f"{path} uses a different configuration. Use a new --output.")
    else:
        write_json(path, configuration)


def check_benchmark_manifest(path, configuration):
    """Carry forward results from compatible benchmark revisions."""
    if path.is_file():
        original = json.loads(path.read_text())
        old_dps_hashes = {**configuration["implementation_sha256"], "dps_baseline.py": PREVIOUS_DPS_HASH}
        for digest in PREVIOUS_BENCHMARK_HASHES:
            previous_hashes = {**old_dps_hashes, "evaluation/imagenet_benchmark.py": digest}
            candidates = [previous_hashes]
            if "projection_methods" not in configuration:
                candidates.append({**previous_hashes, "evaluation/imagenet_evaluation.py": PREVIOUS_EVALUATION_HASH})
            if any(original == {**configuration, "implementation_sha256": hashes} for hashes in candidates):
                write_json(path, configuration)
                return
        legacy = configuration.copy()
        del legacy["dps_scale"]
        legacy["scale_candidates"] = [0.1, 0.3, 1.0]
        for legacy_hashes in calibrated_dps_implementation_hashes(old_dps_hashes):
            if original == {**legacy, "implementation_sha256": legacy_hashes}:
                database = path.with_name("results.sqlite")
                if database.is_file():
                    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
                        has_cases = conn.execute(
                            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'cases'"
                        ).fetchone()
                        if has_cases and conn.execute(
                            "SELECT 1 FROM cases WHERE family IN ('dps', 'dps_1000') LIMIT 1"
                        ).fetchone():
                            raise ValueError(
                                f"{path.parent} has completed DPS results using calibrated scales. "
                                "Use a new --output for the fixed-scale run."
                            )
                write_json(path, configuration)
                return
    check_manifest(path, configuration)


def main(*, family=None):
    description = ("Evaluate Wiener and diffusion variants on the DDRM ImageNet validation list."
                   if family is None else f"Run the {family} family of the ImageNet benchmark.")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--observations", type=Path, help="Directory with prepared clean and noisy arrays.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--protocol", choices=DPS_STEPS_BY_PROTOCOL, default="main",
                        help="Default: main, with 1,000 DPS steps.")
    if family is None:
        parser.add_argument("--methods", nargs="+", choices=FAMILIES,
                            help="Method families to run. Default: ddrm wiener dps.")
        parser.add_argument("--wiener-only", action="store_true")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N images in list order.")
    parser.add_argument("--calibration-limit", type=int, help="Limit the held-out Wiener calibration split.")
    parser.add_argument("--sigmas", type=parse_sigma8, nargs="+",
                        help="Noise levels in 8-bit units. Default for main: 25.")
    parser.add_argument("--dps-steps", type=int, help="Defaults to the selected protocol's step count.")
    parser.add_argument("--gallery-count", type=int, default=6)
    args = parser.parse_args()
    if family is not None:
        args.methods = (family,)
    elif args.wiener_only:
        if args.methods:
            parser.error("Use one of --wiener-only and --methods.")
        args.methods = ("wiener",)
    else:
        args.methods = args.methods or FAMILIES
    if args.dps_steps is None:
        args.dps_steps = DPS_STEPS_BY_PROTOCOL[args.protocol]
    if not 2 <= args.dps_steps <= 1000:
        parser.error("--dps-steps must be between 2 and 1000")
    if any(n is not None and n < 1 for n in (args.limit, args.calibration_limit)):
        parser.error("--limit and --calibration-limit must be positive")
    if args.gallery_count < 0:
        parser.error("--gallery-count must be nonnegative")
    if args.sigmas is not None and len(set(args.sigmas)) != len(args.sigmas):
        parser.error("--sigmas must contain distinct values")
    if args.protocol == "reference":
        if args.sigmas not in (None, [REFERENCE_SIGMA8]) or args.dps_steps != 100:
            parser.error("The reference protocol uses sigma 12.75/255 and compares DPS-100 with DPS-1000.")
        args.sigmas = [REFERENCE_SIGMA8]
        args.limit = args.limit or REFERENCE_LIMIT
        args.calibration_limit = args.calibration_limit or REFERENCE_LIMIT
        args.observations = args.observations or args.dataset / "observations_reference"
    else:
        args.sigmas = args.sigmas or ([MAIN_SIGMA8] if args.protocol == "main" else list(DEFAULT_SIGMAS))
        default_observations = args.dataset / "observations"
        if args.observations is None and (default_observations / "manifest.json").is_file():
            args.observations = default_observations
    if args.output is None:
        name = f"imagenet_{args.protocol}"
        if args.protocol == "main":
            name += "_sigma_" + "_".join(map(str, args.sigmas))
        args.output = ROOT / "outputs" / name
    run(args)
