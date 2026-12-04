"""Show paired consistency corrections for saved and newly sampled examples."""

import json

import matplotlib.pyplot as plt
import numpy as np

from optimization_consistency import discrepancy_ball_projection
from denoising import add_gaussian_noise, image_metrics, load_image


def _load_example(directory):
    metadata = json.loads((directory / "experimento.json").read_text())
    with np.load(directory / "demo_arrays.npz") as archive:
        arrays = {key: archive[key] for key in ("clean", "observed", "ddrm", "dps")
                  if key in archive.files}
    return metadata["image"], metadata["sigma_8bit"], arrays


def gallery_examples(root, extra_indices, *, generate_missing=False, dps_steps=100):
    """Yield saved pilots and additional validation examples, caching GPU results."""
    outputs = root / "outputs"
    for name in ("diffusion_comparison_rgb256", "ddrm_rgb256_pilot"):
        directory = outputs / name
        if (directory / "demo_arrays.npz").is_file():
            yield _load_example(directory)

    if not extra_indices:
        return
    manifest = json.loads((outputs / "wiener_rgb256" / "experimento.json").read_text())
    dataset = root / "data" / "tiny-imagenet-200"
    cache = outputs / "experiment_b_gallery"
    sigma8, sampler_seed = 25, 123
    sigma = sigma8 / 255
    model = None

    for index in extra_indices:
        path = manifest["evaluation_paths"][index]
        noise_seed = 9001 + index
        filename = (
            f"{dataset.joinpath(path).stem}_rgb256_sigma{sigma8}"
            f"_noise{noise_seed}_sampler{sampler_seed}_ddrm20_dps{dps_steps}.npz"
        )
        target = cache / filename
        if target.is_file():
            with np.load(target) as archive:
                yield path, sigma8, dict(archive)
            continue
        if not generate_missing:
            continue
        if model is None:
            import torch
            if not torch.cuda.is_available():
                print("CUDA indisponível nesta sessão. A galeria usa as restaurações salvas.")
                return
            from ddrm_baseline import denoise_ddrm, load_pretrained_model
            from dps_baseline import denoise_dps

            model = load_pretrained_model(device="cuda", use_fp16=False)
        print(f"Restaurando {path} com DDRM (20 passos) e DPS ({dps_steps} passos)...")
        clean = load_image(dataset / path, "RGB", image_size=256)
        observed = add_gaussian_noise(clean, sigma, np.random.default_rng(noise_seed))
        ddrm = denoise_ddrm(observed, sigma, model, steps=20, seed=sampler_seed)
        dps, _ = denoise_dps(observed, sigma, model, steps=dps_steps, seed=sampler_seed)
        arrays = dict(clean=clean, observed=observed, ddrm=ddrm, dps=dps)
        cache.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **arrays)
        yield path, sigma8, arrays


def show_gallery_example(path, sigma8, arrays, *, factor=1):
    """Plot the same input and outputs, with before/after PSNR and SSIM."""
    clean, observed = arrays["clean"], arrays["observed"]
    response = np.ones(clean.shape[:2])
    tau = factor * observed.size * (sigma8 / 255)**2
    panels = {"Referência": clean, "Observação ruidosa": observed}
    for method in ("ddrm", "dps"):
        if method not in arrays:
            continue
        original = arrays[method]
        projected = discrepancy_ball_projection(original, observed, response, tau)
        status = "ativa" if projected.active else "inativa"
        panels[f"{method.upper()} original"] = original
        panels[f"{method.upper()} + projeção\n({status})"] = projected.estimate

    axes_count = len(panels)
    fig, axes = plt.subplots(1, axes_count, figsize=(3 * axes_count, 3.6),
                             layout="constrained")
    for ax, (label, estimate) in zip(axes, panels.items()):
        ax.imshow(np.clip(estimate, 0, 1), interpolation="nearest")
        if label != "Referência":
            metrics = image_metrics(clean, estimate)
            label += f"\n{metrics['psnr_db']:.2f} dB | SSIM {metrics['ssim']:.3f}"
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(f"{path.rsplit('/', 1)[-1]} | ruído {sigma8}/255 | projeção c={factor:g}")
    plt.show()
    plt.close(fig)
