#!/usr/bin/env python3
"""Run Experiment B2 on saved RGB256 diffusion restorations."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_preparation.prepare_imagenet_noisy import PreparedObservations, parse_sigma8
from data_preparation.prepare_imagenet_val import DEFAULT_DATASET, IMAGE_NAME
from denoising import image_metrics
from evaluation.imagenet_reports import restoration_path
from optimization_consistency import (
    discrepancy_ball_projection, kkt_diagnostics, penalized_correction,
    residual_energy,
)


def load_benchmark_case(output, dataset, observations, image, sigma8):
    """Load a shared observation and both saved baseline estimates.

    @param output Directory of the completed or partially completed benchmark.
    @param dataset ImageNet dataset containing the split manifest.
    @param observations Optional prepared observations directory.
    @param image ImageNet JPEG filename.
    @param sigma8 Noise standard deviation in 8-bit intensity units.
    @return Case arrays, noise standard deviation in image units, and source metadata.
    """
    manifest = json.loads((output / "manifest.json").read_text())
    if observations is None:
        folder = "observations_reference" if manifest["protocol"] == "reference" else "observations"
        observations = dataset / folder
    prepared = PreparedObservations(observations, dataset, [sigma8])
    if prepared.manifest_sha256 != manifest["observations_manifest_sha256"]:
        raise ValueError("The prepared observations do not match the benchmark manifest.")
    if sigma8 not in manifest["sigma_8bit"]:
        raise ValueError(f"Noise level {sigma8}/255 was not used in this benchmark.")

    arrays = {"clean": prepared.load(image), "observed": prepared.load(image, sigma8)}
    for method in ("dps", "ddrm"):
        path = restoration_path(output, method, image, sigma8)
        arrays[method] = np.load(path, allow_pickle=False)
    source = {
        "source_benchmark": str(output.resolve()),
        "source_image": image,
        "observations_manifest_sha256": prepared.manifest_sha256,
    }
    return arrays, sigma8 / 255, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    input_source = parser.add_mutually_exclusive_group()
    input_source.add_argument(
        "--arrays", type=Path,
        default=ROOT / "outputs" / "diffusion_comparison_rgb256" / "demo_arrays.npz")
    input_source.add_argument("--benchmark", type=Path, help="Read a case from a benchmark output directory.")
    parser.add_argument(
        "--experiment", type=Path,
        default=ROOT / "outputs" / "diffusion_comparison_rgb256" / "experimento.json")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "outputs" / "experiment_b_identity")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--image", help="ImageNet JPEG filename for --benchmark.")
    parser.add_argument("--sigma8", type=parse_sigma8, help="8-bit noise level for --benchmark.")
    args = parser.parse_args()
    if args.benchmark:
        if not args.image or not IMAGE_NAME.fullmatch(args.image) or args.sigma8 is None:
            parser.error("--benchmark requires --image with an ImageNet JPEG filename and --sigma8.")
        arrays, sigma, source_metadata = load_benchmark_case(
            args.benchmark, args.dataset, args.observations, args.image, args.sigma8)
    else:
        if args.image or args.sigma8 is not None or args.observations:
            parser.error("--image, --sigma8 and --observations require --benchmark.")
        required = ("clean", "observed", "ddrm", "dps")
        with np.load(args.arrays, allow_pickle=False) as saved:
            missing = set(required) - set(saved.files)
            if missing:
                raise ValueError(f"Missing arrays: {sorted(missing)}")
            arrays = {name: saved[name] for name in required}
        experiment = json.loads(args.experiment.read_text())
        sigma = experiment["sigma_8bit"] / 255
        source_metadata = {
            "source_arrays": str(args.arrays.resolve()),
            "source_experiment": str(args.experiment.resolve()),
        }
    args.output.mkdir(parents=True, exist_ok=True)

    clean, observed = arrays["clean"], arrays["observed"]
    response = np.ones(clean.shape[:2])
    degrees = clean.size
    expected_noise_energy = degrees * sigma**2

    rows, kkt_rows, estimates = [], [], {}
    sources = {"DDRM": arrays["ddrm"], "DPS": arrays["dps"]}
    effective_weights = [0, 0.1, 0.3, 1, 3, 10, 100]
    discrepancy_factors = [0.5, 1.0, 1.5]

    def register(source, family, parameter, estimate, reference):
        energy = residual_energy(estimate, observed, response)
        rows.append({
            "source": source, "correction": family, "parameter": parameter,
            "residual_energy": energy,
            "normalized_discrepancy": energy / expected_noise_energy,
            "distance_from_source": float(np.linalg.norm(estimate - reference)),
            **image_metrics(clean, estimate),
        })

    for source, reference in sources.items():
        estimates[(source, "original")] = reference
        register(source, "original", 0.0, reference, reference)
        for weight in effective_weights[1:]:
            estimate = penalized_correction(reference, observed, response, weight)
            register(source, "penalty", weight, estimate, reference)

        # Equality with A=I is exactly the noisy measurement.
        register(source, "exact equality", np.inf, observed, reference)

        for factor in discrepancy_factors:
            tau = factor * expected_noise_energy
            projection = discrepancy_ball_projection(
                reference, observed, response, tau)

            register(source, "discrepancy ball", factor, projection.estimate, reference)

            diagnostics = kkt_diagnostics(
                reference, projection, observed, response, tau)

            kkt_rows.append({
                "source": source, "factor": factor, "tau": tau,
                "multiplier": projection.multiplier,
                "active": projection.active, "iterations": projection.iterations,
                "residual_energy": projection.residual_energy,
                **diagnostics,
            })
            estimates[(source, f"ball c={factor:g}")] = projection.estimate

    results = pd.DataFrame(rows)
    kkt = pd.DataFrame(kkt_rows)
    results.to_csv(args.output / "corrections.csv", index=False)
    kkt.to_csv(args.output / "kkt.csv", index=False)

    # Compare the same saved restoration before and after the noise-based projection.
    paired = results.loc[
        results.correction.eq("original")
        | (results.correction.eq("discrepancy ball") & results.parameter.eq(1.0)),
        ["source", "correction", "normalized_discrepancy", "psnr_db", "ssim", "mse"],
    ].copy()
    paired.to_csv(args.output / "paired_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for source, group in results.groupby("source"):
        penalty = group[group.correction.isin(["original", "penalty"])]
        axes[0].plot(penalty.normalized_discrepancy, penalty.psnr_db, "o-", label=source)
        axes[1].plot(penalty.normalized_discrepancy, penalty.ssim, "o-", label=source)
    for axis, ylabel in zip(axes, ["PSNR (dB)", "SSIM"]):
        axis.set_xscale("log")
        axis.set_xlabel(r"$\|\hat S-X\|^2/(m\sigma_N^2)$")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=.3)
        axis.legend()
    fig.suptitle("Penalidade: fidelidade à medição × fidelidade à referência")
    fig.savefig(args.output / "pareto_penalty.png", dpi=140)
    plt.close(fig)

    for source in sources:
        selected = {
            "Referência": clean,
            "Observação": observed,
            source: estimates[(source, "original")],
            "Bola c=1": estimates[(source, "ball c=1")],
        }
        fig, axes = plt.subplots(1, 5, figsize=(17, 3.8), layout="constrained")
        for axis, (label, image) in zip(axes, selected.items()):
            axis.imshow(np.clip(image, 0, 1))
            axis.set_title(label)
            axis.axis("off")
        fig.suptitle(f"Correções sobre {source}; clipping apenas na exibição")
        fig.savefig(args.output / f"visual_{source.lower()}.png", dpi=140)
        plt.close(fig)

    manifest = {
        "status": "single-image Experiment B2; parameters not selected for a final benchmark",
        **source_metadata,
        "operator": "identity",
        "sigma": sigma,
        "degrees_of_freedom": degrees,
        "expected_noise_energy": expected_noise_energy,
        "effective_penalty_weights": effective_weights,
        "penalty_parameterization": "weight=lambda/sigma^2 in 0.5||x-z||^2 + weight/2||Ax-y||^2",
        "discrepancy_factors": discrepancy_factors,
        "tau": "factor * m * sigma^2",
        "metric_clipping": False,
        "warning": "Reference-based metrics make this exploratory; tune on calibration data.",
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(results.to_string(index=False))
    print("\nKKT diagnostics\n", kkt.to_string(index=False))
    print("\nResults:", args.output)


if __name__ == "__main__":
    main()
