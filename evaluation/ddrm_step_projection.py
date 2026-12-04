"""Compare standard DDRM, final projection, and projection at every step."""

import argparse
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
import torch

from data_preparation.prepare_imagenet_noisy import PreparedObservations, parse_sigma8, sha256, write_atomic, write_json
from data_preparation.prepare_imagenet_val import DEFAULT_DATASET, ROOT
from ddrm_baseline import CHECKPOINT, denoise_ddrm, load_pretrained_model
from denoising import image_metrics
from evaluation.imagenet_reports import restoration_path, write_csv
from optimization_consistency import project_identity_ball


class ProjectedPrediction(torch.nn.Module):
    """Pass the projected clean prediction to the official DDRM transition."""

    def __init__(self, model, observed, sigma, c=1.0):
        super().__init__()
        self.model = model
        # Match the observation conversion and diffusion schedule in ddrm_baseline.
        device = next(model.parameters()).device
        observation = torch.from_numpy(np.asarray(observed, dtype=np.float32))
        self.center = 2 * observation.permute(2, 0, 1).unsqueeze(0).to(device) - 1
        self.radius = 2 * sigma * np.sqrt(c * observed.size)
        beta = torch.linspace(0.0001, 0.02, 1000, device=device)
        self.alpha = torch.cumprod(1 - beta, dim=0)
        self.projected = []

    def forward(self, state, timestep):
        """Encode the projected clean estimate as noise for the original sampler."""
        epsilon = self.model(state, timestep)[:, :3]
        alpha = self.alpha[timestep.long()].view(-1, 1, 1, 1)
        clean = (state - (1 - alpha).sqrt() * epsilon) / alpha.sqrt()
        difference = clean - self.center
        norm = torch.linalg.vector_norm(difference.flatten(1), dim=1).view(-1, 1, 1, 1)
        active = norm > self.radius
        fraction = self.radius / norm.clamp_min(torch.finfo(norm.dtype).tiny)
        correction = torch.where(active, (1 - fraction) * difference, 0.0)
        self.projected.append(active.flatten())
        return epsilon + (alpha / (1 - alpha)).sqrt() * correction


def denoise_ddrm_projected(observed, sigma, model, *, steps=20, seed=123, eta=0.85, eta_b=1.0, c=1.0):
    """Run DDRM with a projection on each provisional clean estimate.

    @param observed Noisy HWC RGB observation in image units.
    @param sigma Noise standard deviation in image units.
    @param model Pretrained unconditional ImageNet DDRM network.
    @param steps Number of scheduled DDRM updates.
    @param seed Sampler seed, shared with the standard DDRM run.
    @param eta DDRM residual/noise mixing parameter.
    @param eta_b DDRM observation/prediction mixing parameter.
    @param c Radius factor, giving radius sigma * sqrt(c * number of values).
    @return Restored image and number of steps with an active projection.
    """
    if not np.isfinite(c) or c <= 0:
        raise ValueError("c must be positive and finite.")
    wrapped = ProjectedPrediction(model, observed, sigma, c)
    estimate = denoise_ddrm(observed, sigma, wrapped, steps=steps, seed=seed, eta=eta, eta_b=eta_b)
    active = int(torch.cat(wrapped.projected).sum().item()) if wrapped.projected else 0
    return estimate, active


def run(benchmark, dataset, output, sigma8, limit, gallery_count):
    """Evaluate on the saved DDRM inputs, writing a separate attributed study."""
    source = json.loads((benchmark / "manifest.json").read_text())
    gpu_run = json.loads((benchmark / "diffusion_environment.json").read_text())
    folder = "observations_reference" if source["protocol"] == "reference" else "observations"
    inputs = PreparedObservations(dataset / folder, dataset, [sigma8])
    if sigma8 not in source["sigma_8bit"] or source["observations_manifest_sha256"] != inputs.manifest_sha256:
        raise ValueError("The saved observations do not match this benchmark and noise level.")
    if gpu_run["precision"] != "FP32" or gpu_run["checkpoint_sha256"] != sha256(CHECKPOINT):
        raise ValueError("The saved DDRM run used a different checkpoint or precision.")
    sigma = sigma8 / 255
    steps = source["ddrm_steps"]
    eta, eta_b, c = source["ddrm_eta"], source["ddrm_eta_b"], source["projection_c"]

    with sqlite3.connect((benchmark / "results.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        cases = db.execute(
            "SELECT image, payload FROM cases WHERE family = 'ddrm' AND sigma = ? ORDER BY rowid",
            (sigma8,),
        ).fetchall()
    cases = cases[:limit]
    if not cases:
        raise ValueError("No completed DDRM cases at the selected noise level.")
    saved = output / "restorations"
    saved.mkdir(parents=True, exist_ok=True)
    config = dict(benchmark=str(benchmark.resolve()), observations=inputs.manifest_sha256,
                  sigma_8bit=sigma8, steps=steps, eta=eta, eta_b=eta_b, projection_c=c,
                  checkpoint=gpu_run["checkpoint_sha256"], implementation=sha256(Path(__file__)))
    manifest = output / "manifest.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != config:
        raise ValueError("This experiment directory has a different configuration.")
    write_json(manifest, config)
    model = None
    rows = []
    for index, (name, payload) in enumerate(cases, 1):
        baseline = next(row for row in json.loads(payload) if row["method"] == "ddrm")
        clean = inputs.load(name)
        observed = inputs.load(name, sigma8)
        standard = np.load(restoration_path(benchmark, "ddrm", name, sigma8), allow_pickle=False)
        final, final_active = project_identity_ball(standard, observed, sigma * np.sqrt(c * observed.size))
        path = saved / f"{Path(name).stem}.npz"
        if not path.is_file():
            if model is None:
                model = load_pretrained_model(device="cuda", use_fp16=False)
            torch.cuda.synchronize()
            start = time.perf_counter()
            estimate, active = denoise_ddrm_projected(
                observed, sigma, model, steps=steps, seed=baseline["sampler_seed"], eta=eta, eta_b=eta_b, c=c)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            write_atomic(path, lambda stream: np.savez(stream, estimate=estimate, seconds=seconds, active=active))
        with np.load(path, allow_pickle=False) as result:
            estimate, active, seconds = result["estimate"], int(result["active"]), float(result["seconds"])
        for method, image, active_count, elapsed in (
            ("ddrm", standard, 0, baseline["total_seconds"]),
            ("ddrm_final_projection", final, int(final_active), None),
            ("ddrm_step_projection", estimate, active, seconds),
        ):
            rows.append(dict(image=name, method=method, active_projections=active_count,
                             seconds=elapsed, **image_metrics(clean, image)))
        if index <= gallery_count:
            save_comparison(output, name, clean, observed, standard, final, estimate)
        if index == 1 or index % 10 == 0 or index == len(cases):
            print(f"DDRM step projection: {index}/{len(cases)}", flush=True)

    write_csv(output / "per_image.csv", rows)
    summary = []
    for method in ("ddrm", "ddrm_final_projection", "ddrm_step_projection"):
        group = [row for row in rows if row["method"] == method]
        summary.append(dict(method=method, images=len(group), **{
            key: float(np.mean([row[key] for row in group]))
            for key in ("psnr_db", "ssim", "mse", "active_projections")
        }))
    write_csv(output / "summary.csv", summary)
    print(f"Reports: {output}")


def save_comparison(output, name, clean, observed, standard, final, step):
    """Export a side-by-side comparison without clipping data used for metrics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gallery = output / "gallery"
    gallery.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.2), layout="constrained")
    for axis, label, image in zip(
        axes, ("Referência", "Observação", "DDRM", "Projeção final", "Projeção por passo"),
        (clean, observed, standard, final, step),
    ):
        axis.imshow(np.clip(image, 0, 1))
        if label != "Referência":
            label += f" · {image_metrics(clean, image)['psnr_db']:.2f} dB"
        axis.set_title(label)
        axis.axis("off")
    fig.savefig(gallery / f"{Path(name).stem}.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=ROOT / "outputs" / "imagenet_main_sigma_25")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sigma8", type=parse_sigma8, default=25)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--gallery-count", type=int, default=4)
    args = parser.parse_args()
    if args.limit < 1 or args.gallery_count < 0:
        parser.error("Use a positive --limit and a nonnegative --gallery-count.")
    output = args.output or ROOT / "outputs" / f"ddrm_step_projection_sigma_{args.sigma8}"
    run(args.benchmark, args.dataset, output, args.sigma8, args.limit, args.gallery_count)


if __name__ == "__main__":
    main()
