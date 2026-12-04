#!/usr/bin/env python3
"""Sweep the DPS guidance scale on held-out ImageNet calibration images.

Select the scale on the calibration split only. Use --split evaluation solely to
compare the already selected scale with existing benchmark rows on the same images.
The normalized discrepancy ||x - y||^2 / (m sigma^2) of a posterior sample is
close to 1; values well above 1 indicate that guidance does not fit the measurement.
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_preparation.prepare_imagenet_noisy import PreparedObservations, read_splits, seeds
from data_preparation.prepare_imagenet_val import DEFAULT_DATASET
from ddrm_baseline import load_pretrained_model
from denoising import image_metrics
from dps_baseline import denoise_dps


def result_path(output, name, sigma8, steps, scale):
    return output / "restorations" / f"{Path(name).stem}_sigma{sigma8:g}_steps{steps}_scale{scale:g}.npz"


def restore(model, observed, sigma, seed, steps, scale):
    """Return the DPS estimate, residual trace, elapsed seconds, and divergence flag."""
    torch.cuda.synchronize()
    started = time.perf_counter()
    try:
        estimate, trace = denoise_dps(observed, sigma, model, steps=steps, seed=seed,
                                      scale=scale, progress=False)
    except FloatingPointError:
        return None, np.empty((0, 2)), time.perf_counter() - started, True
    torch.cuda.synchronize()
    residuals = np.array([[row["timestep"], row["residual_norm"]] for row in trace])
    return estimate, residuals, time.perf_counter() - started, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--observations", type=Path, help="Default: <dataset>/observations.")
    parser.add_argument("--split", choices=("calibration", "evaluation"), default="calibration")
    parser.add_argument("--limit", type=int, default=6, help="First N images of the split.")
    parser.add_argument("--scales", type=float, nargs="+", default=[0.4, 1.0, 2.0, 4.0, 8.0])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--sigma8", type=float, default=25)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(scale <= 0 for scale in args.scales):
        parser.error("Scales must be positive.")
    if not torch.cuda.is_available():
        raise RuntimeError("DPS needs CUDA.")

    output = args.output or ROOT / "outputs" / (
        f"dps_scale_{args.split}_sigma_{args.sigma8:g}_steps_{args.steps}")
    (output / "restorations").mkdir(parents=True, exist_ok=True)
    names = read_splits(args.dataset)[args.split][:args.limit]
    prepared = PreparedObservations(args.observations or args.dataset / "observations",
                                    args.dataset, [args.sigma8])
    sigma = args.sigma8 / 255
    model = load_pretrained_model(device="cuda", use_fp16=False)

    rows = []
    for name in names:
        clean, observed = prepared.load(name), prepared.load(name, args.sigma8)
        _, seed = seeds(name, args.sigma8)
        target = sigma * 2 * np.sqrt(observed.size)  # sigma * sqrt(n) in model units
        for scale in args.scales:
            path = result_path(output, name, args.sigma8, args.steps, scale)
            if not path.is_file():
                print(f"{name} | scale {scale:g} | {args.steps} steps", flush=True)
                estimate, residuals, seconds, diverged = restore(
                    model, observed, sigma, seed, args.steps, scale)
                arrays = dict(residuals=residuals, seconds=seconds, diverged=diverged)
                if estimate is not None:
                    arrays["estimate"] = estimate.astype(np.float32)
                np.savez_compressed(path, **arrays)
            with np.load(path) as saved:
                row = dict(image=name, split=args.split, sigma_8bit=args.sigma8,
                           steps=args.steps, scale=scale, sampler_seed=seed,
                           diverged=bool(saved["diverged"]), seconds=float(saved["seconds"]))
                if not row["diverged"]:
                    estimate = saved["estimate"].astype(np.float64)
                    residuals = saved["residuals"]
                    row.update(image_metrics(clean, estimate))
                    row["discrepancy"] = float(np.mean((estimate - observed) ** 2) / sigma**2)
                    # Last Tweedie residual relative to the expected noise norm sigma*sqrt(n).
                    row["final_tweedie_residual_ratio"] = float(residuals[-1, 1] / target)
            rows.append(row)

    per_image = pd.DataFrame(rows)
    per_image.to_csv(output / "per_image.csv", index=False)
    valid = per_image[~per_image["diverged"]]
    summary = valid.groupby("scale").agg(
        n=("image", "size"), psnr_db=("psnr_db", "mean"), psnr_std=("psnr_db", "std"),
        ssim=("ssim", "mean"), discrepancy=("discrepancy", "mean"),
        seconds=("seconds", "mean"),
    ).join(per_image.groupby("scale")["diverged"].sum().rename("diverged"), how="outer")
    summary.to_csv(output / "summary.csv")
    print(summary.round(3).to_string())
    if args.split == "calibration" and len(valid):
        print(f"Selected scale by mean calibration PSNR: {summary['psnr_db'].idxmax():g}")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
