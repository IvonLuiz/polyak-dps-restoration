#!/usr/bin/env python3
"""Compare DPS and DPS with per-step projection for periodic Gaussian blur."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_preparation.prepare_imagenet_noisy import (
    load_clean, parse_sigma8, read_splits, seeds, write_json,
)
from data_preparation.prepare_imagenet_val import DEFAULT_DATASET
from ddrm_baseline import load_pretrained_model
from denoising import add_gaussian_noise, image_metrics
from dps_baseline import _fixed_update, ddpm_prediction, diffusion_schedule, frozen_model
from evaluation.imagenet_reports import write_csv
from optimization_quadratic import otf_gaussiana


@torch.no_grad()
def project_blur(prediction, observed_fft, response, radius):
    """Project a clean prediction onto ||H s - y|| <= radius using Fourier bisection."""
    spectrum = torch.fft.fft2(prediction, norm="ortho")
    residual = response * spectrum - observed_fft
    energy = residual.abs().square()
    target = radius**2
    if energy.sum().item() <= target:
        return prediction, False

    power = response.square()

    def discrepancy(weight):
        return (energy / (1 + weight * power).square()).sum().item()

    low, high = 0.0, 1.0
    for _ in range(80):
        if discrepancy(high) <= target:
            break
        low, high = high, high * 2
    else:
        raise FloatingPointError("Could not bracket a feasible blur projection.")
    for _ in range(24):
        mid = (low + high) / 2
        if discrepancy(mid) <= target:
            high = mid
        else:
            low = mid
    corrected = spectrum - (high * response / (1 + high * power)) * residual
    return torch.fft.ifft2(corrected, norm="ortho").real, True


def restore(observed, response, sigma, model, *, steps, scale, seed, project):
    """Run a DPS trajectory with the same Gaussian blur in guidance and projection.

    @param observed BCHW observation in model units.
    @param response HxW real periodic Gaussian transfer function.
    @param sigma Measurement noise standard deviation in model units.
    @param model Pretrained noise predictor with a learned variance head.
    @param steps Number of diffusion updates.
    @param scale Fixed DPS guidance scale.
    @param seed Seed for the starting state and DDPM proposal noise.
    @param project Whether to project the predicted clean image at every step.
    @return Restored BCHW tensor in model units and number of active projections.
    """
    device = observed.device
    schedule = {
        key: torch.as_tensor(value, device=device, dtype=torch.long if key == "timesteps" else observed.dtype)
        for key, value in diffusion_schedule(steps).items()
    }
    observed_fft = torch.fft.fft2(observed, norm="ortho")
    radius = sigma * np.sqrt(observed.numel())
    active_count = 0
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), frozen_model(model), torch.enable_grad():
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        state = torch.randn_like(observed)
        for index in range(steps - 1, -1, -1):
            state = state.detach().requires_grad_(True)
            timestep = schedule["timesteps"][index].reshape(1)
            output = model(state, timestep)
            proposal, log_variance, clean = ddpm_prediction(state, output, schedule, index)
            prediction = torch.fft.ifft2(response * torch.fft.fft2(clean, norm="ortho"), norm="ortho").real
            gradient, = torch.autograd.grad(torch.linalg.vector_norm(observed - prediction), state)
            if project:
                projected, active = project_blur(clean, observed_fft, response, radius)
                active_count += int(active)
                proposal = proposal.detach() + schedule["coef_clean"][index] * (projected - clean.detach())
            state = _fixed_update(state, proposal, log_variance, index, gradient, scale)
            del output, proposal, log_variance, clean, prediction, gradient
    if not torch.isfinite(state).all():
        raise FloatingPointError("Gaussian blur DPS produced non-finite values.")
    return state, active_count


def save_example(output, name, panels, metrics):
    """Save the reference, observation, and both restored images as a panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9), layout="constrained")
    for ax, (label, image) in zip(axes, panels):
        ax.imshow(np.clip(image, 0, 1))
        if label in metrics:
            label += f"\n{metrics[label]['psnr_db']:.2f} dB · SSIM {metrics[label]['ssim']:.3f}"
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    fig.savefig(output / f"{name}.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "dps_gaussian_blur_pilot")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--blur-sigma", type=float, default=2.0, help="Gaussian blur width in pixels.")
    parser.add_argument("--sigma8", type=parse_sigma8, default=25, help="Noise deviation on the 8-bit scale.")
    parser.add_argument("--scale", type=float, default=0.4)
    args = parser.parse_args()
    if (not 1 <= args.limit <= 1000 or not 2 <= args.steps <= 1000
            or not np.isfinite(args.blur_sigma) or args.blur_sigma <= 0
            or not np.isfinite(args.scale) or args.scale < 0):
        parser.error("Use 1–1000 images, 2–1000 steps, positive blur width and nonnegative guidance scale.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the ImageNet checkpoint.")
    names = read_splits(args.dataset)["evaluation"][:args.limit]
    model = load_pretrained_model(device="cuda", use_fp16=False)
    device = next(model.parameters()).device
    response_np = otf_gaussiana((256, 256), args.blur_sigma)
    response = torch.as_tensor(response_np, dtype=torch.float32, device=device)
    sigma = args.sigma8 / 255
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "manifest.json", dict(
        operator="periodic Gaussian blur", blur_sigma_pixels=args.blur_sigma, sigma_8bit=args.sigma8,
        steps=args.steps, scale=args.scale, images=names,
    ))
    rows = []
    for name in names:
        clean = load_clean(args.dataset / "images" / name)
        blurred = np.fft.ifft2(response_np[..., None] * np.fft.fft2(clean, axes=(0, 1)), axes=(0, 1)).real
        noise_seed, seed = seeds(name, args.sigma8)
        observed = add_gaussian_noise(blurred, sigma, np.random.default_rng(noise_seed))
        tensor = torch.as_tensor(observed, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)
        panels = [("Referência", clean), ("Observação", observed)]
        metrics = {"Observação": image_metrics(clean, observed)}
        rows.append(dict(image=name, method="noisy", seconds=0, active_projections=0, **metrics["Observação"]))
        arrays = dict(clean=clean, observed=observed)
        for method, project, label in (
            ("dps", False, "DPS padrão"), ("dps_step_projection", True, "Projeção por passo"),
        ):
            print(f"{name}: {label}", flush=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            state, active = restore(2 * tensor - 1, response, 2 * sigma, model,
                                    steps=args.steps, scale=args.scale, seed=seed, project=project)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            estimate = ((state[0].permute(1, 2, 0) + 1) / 2).cpu().numpy().astype(np.float64)
            arrays[method] = estimate
            panels.append((label, estimate))
            metrics[label] = image_metrics(clean, estimate)
            rows.append(dict(image=name, method=method, seconds=seconds, active_projections=active, **metrics[label]))
        stem = Path(name).stem
        np.savez_compressed(args.output / f"{stem}.npz", **arrays)
        save_example(args.output, stem, panels, metrics)
        write_csv(args.output / "per_image.csv", rows)
    print(f"Reports: {args.output}")


if __name__ == "__main__":
    main()
