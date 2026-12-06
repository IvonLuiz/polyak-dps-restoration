#!/usr/bin/env python3
"""Compare fixed-scale DPS with experimental same-timestep Armijo DPS."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddrm_baseline import load_pretrained_model
from denoising import image_metrics
from dps_baseline import denoise_dps
from evaluation.imagenet_dps import ARMIJO_MAX_TRIALS, DPS_SCALE, measure_dps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--fixed-scale", type=float, default=DPS_SCALE)
    parser.add_argument("--armijo-initial-scale", type=float, default=DPS_SCALE)
    parser.add_argument("--armijo-max-trials", type=int, default=ARMIJO_MAX_TRIALS)
    parser.add_argument(
        "--arrays", type=Path,
        default=ROOT / "outputs" / "diffusion_comparison_rgb256" / "demo_arrays.npz")
    parser.add_argument(
        "--experiment", type=Path,
        default=ROOT / "outputs" / "diffusion_comparison_rgb256" / "experimento.json")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "outputs" / "dps_armijo_pilot")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the pretrained RGB256 DPS comparison.")
    args.output.mkdir(parents=True, exist_ok=True)
    arrays = np.load(args.arrays)
    clean, observed = arrays["clean"], arrays["observed"]
    source_experiment = json.loads(args.experiment.read_text())
    sigma = source_experiment["sigma_8bit"] / 255
    model = load_pretrained_model(device="cuda", use_fp16=False)

    records, restored = [], {}
    configurations = [
        ("fixed", lambda: denoise_dps(
            observed, sigma, model, steps=args.steps, seed=args.seed,
            scale=args.fixed_scale, progress=True)),
        ("armijo", lambda: denoise_dps(
            observed, sigma, model, steps=args.steps, seed=args.seed,
            use_armijo=True, initial_scale=args.armijo_initial_scale,
            max_trials=args.armijo_max_trials, progress=True)),
    ]
    for name, run in configurations:
        result, trace = measure_dps(torch, run, args.steps)
        trace_frame = pd.DataFrame(trace)
        trace_frame.to_csv(args.output / f"trace_{name}.csv", index=False)
        records.append({
            "method": name, "steps": result.steps,
            "network_calls": result.network_calls,
            "seconds": result.seconds,
            "peak_cuda_mb": result.peak_cuda_mib,
            "mean_scale": (args.fixed_scale if name == "fixed"
                           else trace_frame.scale.mean()),
            "acceptance_rate": (np.nan if name == "fixed"
                                else trace_frame.accepted.mean()),
            **image_metrics(clean, result.estimate),
        })
        restored[name] = result.estimate
    np.savez_compressed(
        args.output / "arrays.npz", clean=clean, observed=observed, **restored)
    pd.DataFrame(records).to_csv(args.output / "metrics.csv", index=False)
    manifest = {
        "status": "single-image DPS Armijo pilot; parameters are exploratory",
        "steps": args.steps, "seed": args.seed,
        "fixed_scale": args.fixed_scale,
        "armijo_initial_scale": args.armijo_initial_scale,
        "armijo_max_trials": args.armijo_max_trials,
        "armijo_objective": "same-timestep L2 measurement residual norm",
        "armijo_guarantee": "local proxy only; not the stochastic next state or final quality",
        "source_arrays": str(args.arrays.resolve()),
        "source_experiment": str(args.experiment.resolve()),
        "precision": "FP32",
        "metric_clipping": False,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()
