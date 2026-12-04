#!/usr/bin/env python3
"""Feed saved spectral Wiener restorations to DDRM and DPS on two ImageNet cases."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_preparation.prepare_imagenet_noisy import PreparedObservations, seeds, write_atomic
from data_preparation.prepare_imagenet_val import DEFAULT_DATASET
from ddrm_baseline import denoise_ddrm, load_pretrained_model
from denoising import image_metrics
from dps_baseline import denoise_dps
from evaluation.imagenet_reports import restoration_path, write_csv


def main():
    """Run paired cascades and save per-image metrics and previews."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    benchmark = ROOT / "outputs/imagenet_main_sigma_25"
    output = ROOT / "outputs/wiener_diffusion_pilot"
    output.mkdir(parents=True, exist_ok=True)
    inputs = PreparedObservations(DEFAULT_DATASET / "observations", DEFAULT_DATASET, [25])
    names = ("ILSVRC2012_val_00000651.JPEG", "ILSVRC2012_val_00000293.JPEG")
    model = None
    rows = []
    for name in names:
        stem = Path(name).stem
        clean = inputs.load(name)
        images = {"Observação ruidosa": inputs.load(name, 25)}
        for method, label in (("wiener_spectral", "Wiener espectral"),
                              ("ddrm", "DDRM · 20"), ("dps", "DPS · 1.000")):
            images[label] = np.load(restoration_path(benchmark, method, name, 25), allow_pickle=False)
        wiener = images["Wiener espectral"]
        _, seed = seeds(name, 25)
        for label, method in (("Wiener → DDRM", "wiener_ddrm"), ("Wiener → DPS", "wiener_dps")):
            path = output / f"{stem}_{method}.npy"
            if not path.is_file():
                if model is None:
                    model = load_pretrained_model(device="cuda", use_fp16=False)
                print(f"{name}: {label}", flush=True)
                start = time.perf_counter()
                # Keep the nominal noise parameter fixed to isolate the input change.
                if method == "wiener_ddrm":
                    estimate = denoise_ddrm(wiener, 25 / 255, model, steps=20, seed=seed)
                else:
                    estimate, _ = denoise_dps(wiener, 25 / 255, model, steps=1000,
                                              seed=seed, scale=0.4, progress=False)
                write_atomic(path, lambda stream: np.save(stream, estimate, allow_pickle=False))
                print(f"Saved in {time.perf_counter() - start:.1f} s", flush=True)
            images[label] = np.load(path, allow_pickle=False)
        fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
        for ax in axes.flat:
            ax.axis("off")
        for ax, (label, image) in zip(axes.flat, {"Referência limpa": clean, **images}.items()):
            ax.imshow(np.clip(image, 0, 1))
            if label != "Referência limpa":
                metrics = image_metrics(clean, image)
                rows.append(dict(image=name, method=label, **metrics))
                label += f"\n{metrics['psnr_db']:.2f} dB · SSIM {metrics['ssim']:.3f}"
            ax.set_title(label)
        fig.savefig(output / f"{stem}.png", dpi=150)
        plt.close(fig)
        write_csv(output / "per_image.csv", rows)


if __name__ == "__main__":
    main()
