"""Compare DPS with final and per-step consistency projection on ImageNet."""

import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import torch

from data_preparation.prepare_imagenet_noisy import (
    PreparedObservations, parse_sigma8, read_splits, seeds, sha256, write_atomic, write_json,
)
from data_preparation.prepare_imagenet_val import DEFAULT_DATASET, ROOT
from ddrm_baseline import CHECKPOINT, load_pretrained_model
from denoising import image_metrics
from dps_baseline import denoise_dps
from evaluation.imagenet_dps import (
    ARMIJO_CONTRACTION, ARMIJO_MAX_TRIALS, ARMIJO_SUFFICIENT_DECREASE, DPS_SCALE,
)
from evaluation.imagenet_reports import write_csv
from optimization_consistency import project_identity_ball


METHODS = ("dps", "dps_final_projection", "dps_step_projection")
SAMPLED_METHODS = ("dps", "dps_step_projection")
INDIVIDUAL_METHODS = {
    "dps": ("dps", "_dps_only"),
    "projection": ("dps_step_projection", "_projection_only"),
    "armijo": ("dps_armijo", "_armijo_only"),
}
PREVIOUS_EXPERIMENT_SHA256 = "f02145abd48ebf7712e6ba1507c24244e579b3301b1eddb5194091898d4d947c"
PREVIOUS_ARMIJO_HASHES = (
    "19248052a61a1c1b7367a69b9cdc4c11676e91e380a69806f4f4b3e0bdbf5f00",
    "4f80a8dae5ffe97bb674226d350a54836e5bd8f55d0afcb28900a52dae652981",
    "6115ef108a5c6f04293975bf651de93862fc1fee7352b95a1c0ca7b01c33b2de",
)
ARMIJO_OPTIONS = dict(
    initial_scale=DPS_SCALE, contraction=ARMIJO_CONTRACTION,
    sufficient_decrease=ARMIJO_SUFFICIENT_DECREASE, max_trials=ARMIJO_MAX_TRIALS,
)


def export(output, rows, methods, *, suffix):
    """Write summaries for the selected methods."""
    write_csv(output / f"per_image{suffix}.csv", rows)
    summary = []
    for method in methods:
        group = [row for row in rows if row["method"] == method]
        if group:
            summary.append(dict(method=method, images=len(group), **{
                key: float(np.mean([row[key] for row in group]))
                for key in ("psnr_db", "ssim", "mse", "active_projections", "seconds")
            }))
    write_csv(output / f"summary{suffix}.csv", summary)


def run(args):
    names = read_splits(args.dataset)["evaluation"][:args.limit]
    inputs = PreparedObservations(args.dataset / "observations", args.dataset, [args.sigma8])
    config = dict(
        observations=inputs.manifest_sha256, sigma_8bit=args.sigma8, steps=args.steps,
        scale=DPS_SCALE, checkpoint_sha256=sha256(CHECKPOINT),
        sampler_sha256=sha256(ROOT / "dps_baseline.py"),
        experiment_sha256=sha256(Path(__file__)),
        armijo=ARMIJO_OPTIONS,
    )
    manifest = args.output / "manifest.json"
    if manifest.is_file():
        original = json.loads(manifest.read_text())
        previous = dict(config, experiment_sha256=PREVIOUS_EXPERIMENT_SHA256)
        del previous["armijo"]
        compatible = [previous, *(dict(config, experiment_sha256=digest) for digest in PREVIOUS_ARMIJO_HASHES)]
        if original in compatible:
            write_json(manifest, config)
        elif original != config:
            raise ValueError("This output folder belongs to a different experiment.")
    else:
        write_json(manifest, config)

    saved = args.output / "restorations"
    if args.method is not None:
        method, suffix = INDIVIDUAL_METHODS[args.method]
        sampled_methods = methods = (method,)
    else:
        extra = ("dps_armijo",) if args.with_armijo else ()
        sampled_methods = SAMPLED_METHODS + extra
        methods = METHODS + extra
        suffix = "_with_armijo" if args.with_armijo else ""
    for method in sampled_methods:
        (saved / method).mkdir(parents=True, exist_ok=True)
    sigma = args.sigma8 / 255
    model = None
    rows = []
    for index, name in enumerate(names, 1):
        clean = inputs.load(name)
        observed = inputs.load(name, args.sigma8)
        _, seed = seeds(name, args.sigma8)
        restored = {}
        for method in sampled_methods:
            path = saved / method / f"{Path(name).stem}.npz"
            if not path.is_file():
                if model is None:
                    model = load_pretrained_model(device="cuda", use_fp16=False)
                print(f"{index}/{len(names)} {name} {method}: running {args.steps} steps", flush=True)
                torch.cuda.synchronize()
                start = time.perf_counter()
                estimate, trace = denoise_dps(
                    observed, sigma, model, steps=args.steps, scale=DPS_SCALE, seed=seed,
                    progress=False, project_each_step=(method == "dps_step_projection"),
                    use_armijo=(method == "dps_armijo"), **ARMIJO_OPTIONS,
                )
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                active = sum(row.get("projection_active", False) for row in trace)
                write_atomic(path, lambda stream: np.savez(
                    stream, estimate=estimate, seconds=seconds, active=active))
            with np.load(path, allow_pickle=False) as result:
                restored[method] = (result["estimate"], float(result["seconds"]), int(result["active"]))

        if "dps_final_projection" in methods:
            standard, standard_seconds, _ = restored["dps"]
            start = time.perf_counter()
            final, active = project_identity_ball(standard, observed, sigma * np.sqrt(observed.size))
            restored["dps_final_projection"] = (
                final, standard_seconds + time.perf_counter() - start, int(active),
            )
        for method in methods:
            image, seconds, active = restored[method]
            rows.append(dict(image=name, method=method, active_projections=active,
                             seconds=seconds, **image_metrics(clean, image)))
        export(args.output, rows, methods, suffix=suffix)
        print(f"Completed {index}/{len(names)} images", flush=True)
    print(f"Reports: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sigma8", type=parse_sigma8, default=25)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--wait-for-lock", action="store_true",
                        help="Wait for the current writer before resuming this output folder.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--with-armijo", action="store_true",
                        help="Add Armijo DPS on the same images and reuse cached restorations.")
    mode.add_argument("--method", choices=INDIVIDUAL_METHODS,
                      help="Run one method: standard DPS, per-step projection, or Armijo.")
    mode.add_argument("--armijo-only", dest="method", action="store_const", const="armijo",
                      help="Alias for --method armijo.")
    args = parser.parse_args()
    if not 1 <= args.limit <= 1000 or not 2 <= args.steps <= 1000:
        parser.error("Use --limit in [1, 1000] and --steps in [2, 1000].")
    args.output = args.output or ROOT / "outputs" / f"dps_step_projection_sigma_{args.sigma8}_steps_{args.steps}"
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not args.wait_for_lock:
                parser.exit(1, f"Another comparison is writing to {args.output}. "
                               "Use --wait-for-lock to queue this command.\n")
            print(f"Waiting for the current comparison in {args.output}", flush=True)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX)
            except KeyboardInterrupt:
                parser.exit(130, "Stopped waiting for the comparison.\n")
        run(args)


if __name__ == "__main__":
    main()
